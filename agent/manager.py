from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ManagerResult:
    status: str
    request: str
    plan: Any = None
    execution_result: Any = None
    verification_result: Any = None
    recovery_result: Any = None
    attempts: int = 0
    error: Optional[str] = None
    exception: Optional[Exception] = field(
        default=None,
        repr=False,
        compare=False,
    )
    history: list = field(default_factory=list)
    attempt_history: list = field(default_factory=list)
    checkpoint_task_id: Optional[str] = None
    checkpoint_status: str = "DISABLED"
    checkpoint_error: Optional[str] = None
    memory_errors: list = field(default_factory=list)


class Manager:
    """Planner -> Executor -> Verifier -> Recovery -> Retry loop."""

    MAX_ATTEMPTS = 3

    def __init__(
        self,
        planner=None,
        executor=None,
        verifier=None,
        recovery=None,
        max_attempts=MAX_ATTEMPTS,
        resume_executor=None,
        checkpoint_manager=None,
        checkpoint_executor=None,
        memory_integration=None,
    ):
        self.planner = planner
        self.executor = executor
        self.verifier = verifier
        # Preserve the original Manager contract for legacy callers.
        # M3C execution is fail-stop independently inside the checkpoint path.
        self.recovery = recovery
        self.max_attempts = max(1, max_attempts)
        self.resume_executor = resume_executor
        self.checkpoint_manager = checkpoint_manager
        self.checkpoint_executor = checkpoint_executor
        self.memory_integration = memory_integration

    def _call(self, component, *args, **kwargs):
        if component is None:
            raise RuntimeError("Manager component is not configured.")
        return component(*args, **kwargs)

    @staticmethod
    def _checkpoint_step_lists(plan, results):
        if not isinstance(plan, list) or not all(
            isinstance(step, dict) for step in plan
        ):
            raise ValueError(
                "Checkpointing requires a list of dictionary plan steps."
            )

        if not isinstance(results, list):
            raise ValueError("Checkpoint results must be a list.")

        verified_ids = set()

        for item in results:
            if not isinstance(item, dict):
                continue

            state = str(
                item.get("verification_status", "")
            ).strip().upper()

            if state == "VERIFIED" or item.get("verified") is True:
                step_id = item.get("step_id")
                if step_id is not None:
                    verified_ids.add(str(step_id))

        all_ids = [
            str(step.get("step", index))
            for index, step in enumerate(plan, start=1)
        ]

        completed = [
            step_id for step_id in all_ids
            if step_id in verified_ids
        ]
        pending = [
            step_id for step_id in all_ids
            if step_id not in verified_ids
        ]

        return completed, pending

    def _save_checkpoint(
        self,
        context,
        stage,
        results,
        create_only=False,
    ):
        completed, pending = self._checkpoint_step_lists(
            context["plan"],
            results,
        )

        saved_checkpoint = self.checkpoint_manager.save(
            task_id=context["task_id"],
            request=context["request"],
            stage=stage,
            completed_steps=completed,
            pending_steps=pending,
            plan=context["plan"],
            execution_state={
                "plan": context["plan"],
                "results": list(results),
            },
            create_only=create_only,
            owner_id=context["owner_id"],
            agent_id=context["agent_id"],
            expected_revision=context.get("checkpoint_revision"),
        )
        context["checkpoint_revision"] = saved_checkpoint.get("revision", 0)
        return saved_checkpoint

    @staticmethod
    def _manifest_steps_from_plan(plan):
        """Build the Manifest V1 step map using Agent step-ID semantics."""
        if not isinstance(plan, list) or not all(
            isinstance(step, dict) for step in plan
        ):
            raise ValueError(
                "Manifest initialization requires dictionary plan steps."
            )

        manifest_steps = {}

        for index, step in enumerate(plan, start=1):
            step_id = str(step.get("step", index))
            action = step.get("action")

            if not step_id.strip() or len(step_id) > 128:
                raise ValueError("Invalid plan step identifier.")

            if step_id in manifest_steps:
                raise ValueError(
                    f"Duplicate plan step identifier: {step_id}"
                )

            if (
                not isinstance(action, str)
                or not action.strip()
                or len(action) > 128
            ):
                raise ValueError(
                    f"Invalid action for plan step {step_id}."
                )

            resource = {
                key: value
                for key, value in step.items()
                if key not in {"action", "step"}
            }

            manifest_steps[step_id] = {
                "action": action,
                "resource": resource,
                "status": "PENDING",
                "pre_execution_evidence": {},
                "post_execution_evidence": None,
            }

        return manifest_steps

    @staticmethod
    def _journal_step_states_from_history(manifest, journal_events):
        """Build authoritative per-step states from validated Journal history."""

        manifest_steps = manifest.get("steps")
        if not isinstance(manifest_steps, dict):
            raise ValueError("Manifest steps are invalid.")

        if not isinstance(journal_events, list):
            raise ValueError("Journal events are invalid.")

        latest_events = {}

        for event in journal_events:
            if not isinstance(event, dict):
                raise ValueError("Journal contains an invalid event.")

            step_id = event.get("step_id")
            action = event.get("action")
            status = event.get("status")

            if not isinstance(step_id, str) or step_id not in manifest_steps:
                raise ValueError("Journal references an unknown Manifest step.")

            manifest_step = manifest_steps[step_id]
            if not isinstance(manifest_step, dict):
                raise ValueError("Manifest step definition is invalid.")

            if manifest_step.get("action") != action:
                raise ValueError(
                    f"Journal action does not match Manifest step {step_id}."
                )

            if not isinstance(status, str):
                raise ValueError("Journal step status is invalid.")

            latest_events[step_id] = event

        step_states = {}

        for step_id, manifest_step in manifest_steps.items():
            latest_event = latest_events.get(step_id)
            journal_status = (
                latest_event.get("status")
                if latest_event is not None
                else "PENDING"
            )

            if manifest_step.get("status") != journal_status:
                raise ValueError(
                    "Manifest step status does not match Journal history "
                    f"for step {step_id}."
                )

            step_states[str(step_id)] = journal_status

        return step_states

    def _start_checkpoint(
        self,
        task_id,
        request,
        plan,
        owner_id,
        agent_id,
        require_existing_checkpoint=False,
    ):
        if self.checkpoint_manager is None:
            raise RuntimeError(
                "Checkpointing requires a configured CheckpointManager."
            )

        if self.checkpoint_executor is None:
            raise RuntimeError(
                "Checkpointing requires a configured checkpoint_executor."
            )

        if not isinstance(plan, list) or not all(
            isinstance(step, dict) for step in plan
        ):
            raise ValueError(
                "Checkpointing requires a list of dictionary plan steps."
            )

        manager = self.checkpoint_manager

        if manager.exists(
            task_id,
            owner_id=owner_id,
            agent_id=agent_id,
        ):
            checkpoint = manager.load(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            if checkpoint is None:
                raise ValueError(
                    "An existing checkpoint is unreadable or invalid. "
                    "It will not be overwritten."
                )

            checkpoint = manager.load_for_resume(
                task_id,
                request,
                plan,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            if checkpoint is None:
                raise ValueError(
                    "The existing checkpoint does not match this request "
                    "and exact plan. It will not be overwritten."
                )

            if checkpoint.get("stage") not in {"STARTED", "EXECUTING"}:
                raise ValueError(
                    "The existing checkpoint is not in a resumable stage: "
                    f"{checkpoint.get('stage')!r}."
                )

            execution_state = checkpoint["execution_state"]

            # Existing tasks must have a valid Manifest. Never recreate a
            # missing Manifest during resume.
            manifest = manager.load_task_manifest(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            if manifest is None:
                raise ValueError(
                    "Resume blocked: task Manifest is missing. "
                    "Fail-closed reconciliation is required."
                )

            expected_plan_fingerprint = manager._fingerprint(plan)

            if (
                manifest.get("plan_fingerprint")
                != expected_plan_fingerprint
            ):
                raise ValueError(
                    "Resume blocked: Manifest plan fingerprint mismatch."
                )

            expected_manifest_steps = self._manifest_steps_from_plan(plan)
            actual_manifest_steps = manifest.get("steps", {})

            if set(actual_manifest_steps) != set(expected_manifest_steps):
                raise ValueError(
                    "Resume blocked: Manifest step identifiers mismatch."
                )

            for manifest_step_id, expected_step in (
                expected_manifest_steps.items()
            ):
                actual_step = actual_manifest_steps[manifest_step_id]

                if (
                    actual_step.get("action") != expected_step["action"]
                    or actual_step.get("resource")
                    != expected_step["resource"]
                ):
                    raise ValueError(
                        "Resume blocked: Manifest step definition mismatch "
                        f"for {manifest_step_id}."
                    )

            # This validates every historical journal/manifest binding and
            # checks that the latest Manifest is synchronized with the Journal.
            journal_events = manager.load_action_journal(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            journal_step_states = self._journal_step_states_from_history(
                manifest,
                journal_events,
            )

            manifest_hash = manager._manifest_fingerprint(manifest)

            return {
                "task_id": task_id,
                "request": request,
                "plan": plan,
                "owner_id": owner_id,
                "agent_id": agent_id,
                "checkpoint_revision": checkpoint.get("revision", 0),
                "manifest_revision": manifest["revision"],
                "manifest_sha256": manifest_hash,
                "plan_fingerprint": manifest["plan_fingerprint"],
                "journal_events": journal_events,
                "journal_step_states": journal_step_states,
                "resume_state": {
                    "plan": checkpoint["plan"],
                    "results": list(execution_state["results"]),
                    "journal_step_states": dict(journal_step_states),
                    "journal_events": list(journal_events),
                },
                "results": list(execution_state["results"]),
            }

        if require_existing_checkpoint and not manager.exists(
            task_id,
            owner_id=owner_id,
            agent_id=agent_id,
        ):
            raise ValueError(
                "Cannot resume: the requested checkpoint does not exist."
            )

        context = {
            "task_id": task_id,
            "request": request,
            "plan": plan,
            "owner_id": owner_id,
            "agent_id": agent_id,
            "resume_state": None,
            "results": [],
        }

        self._save_checkpoint(
            context,
            stage="STARTED",
            results=[],
            create_only=True,
        )

        # The initial Manifest must be durable before Agent execution.
        # If this save fails, _start_checkpoint raises and no executor runs.
        manifest_steps = self._manifest_steps_from_plan(plan)
        plan_fingerprint = manager._fingerprint(plan)

        manifest = manager.save_task_manifest(
            task_id,
            plan_fingerprint,
            manifest_steps,
            owner_id=owner_id,
            agent_id=agent_id,
            expected_revision=0,
        )

        # Validate the initial Manifest/Journal state before returning
        # an executable checkpoint context.
        journal_events = manager.load_action_journal(
            task_id,
            owner_id=owner_id,
            agent_id=agent_id,
        )

        if journal_events:
            raise ValueError(
                "New task unexpectedly contains action journal events."
            )

        context["manifest_revision"] = manifest["revision"]
        context["manifest_sha256"] = manager._manifest_fingerprint(
            manifest
        )
        context["plan_fingerprint"] = plan_fingerprint
        context["journal_events"] = journal_events
        context["journal_step_states"] = (
            self._journal_step_states_from_history(
                manifest,
                journal_events,
            )
        )

        # First execution receives the same Journal state structure
        # as an explicit resume.
        context["resume_state"] = {
            "plan": plan,
            "results": [],
            "journal_step_states": dict(
                context["journal_step_states"]
            ),
            "journal_events": [],
        }

        return context

    def _finalize_checkpoint(self, result, context):
        if context is None:
            return

        try:
            results = context.get("results", [])

            if isinstance(result.execution_result, list):
                results = list(result.execution_result)

            self._save_checkpoint(
                context,
                stage=result.status,
                results=results,
                create_only=False,
            )

            if result.checkpoint_status != "ERROR":
                result.checkpoint_status = "SAVED"
            return self.checkpoint_manager.load(
                context["task_id"],
                owner_id=context["owner_id"],
                agent_id=context["agent_id"],
            )

        except Exception as exc:
            result.checkpoint_status = "ERROR"
            result.checkpoint_error = str(exc)
            return None

    def _create_failure_marker_if_required(
        self,
        result,
        context,
        callback_failure_evidence,
    ):
        if context is None or result.status not in {
            "ERROR", "FAILED", "UNCONFIRMED", "NEEDS_RECONCILIATION"
        }:
            return

        unresolved_states = {
            "IN_PROGRESS", "ACTION_COMPLETED", "UNCONFIRMED", "NEEDS_RECONCILIATION",
        }
        journal_states = context.get("journal_step_states", {})
        unresolved = (
            isinstance(journal_states, dict)
            and any(state in unresolved_states for state in journal_states.values())
        )

        uncertain_callback = False
        for evidence in callback_failure_evidence:
            status = evidence.get("status")
            stage = evidence.get("stage")
            if status in {
                "ACTION_COMPLETED",
                "VERIFIED",
                "FAILED",
                "UNCONFIRMED",
                "NEEDS_RECONCILIATION",
            }:
                uncertain_callback = True
                break
            if status == "IN_PROGRESS" and stage in {
                "manifest_save_started",
                "manifest_saved",
                "journal_append_started",
                "journal_appended",
                "context_updated",
            }:
                uncertain_callback = True
                break

        if not unresolved and not uncertain_callback:
            return

        revision = context.get("checkpoint_revision")
        try:
            durable_checkpoint = self.checkpoint_manager.load(
                context["task_id"],
                owner_id=context["owner_id"],
                agent_id=context["agent_id"],
            )
            valid, reason = self.checkpoint_manager.validate_checkpoint(
                durable_checkpoint,
                expected_task_id=context["task_id"],
                owner_id=context["owner_id"],
                agent_id=context["agent_id"],
            )
            if (
                not valid
                or durable_checkpoint.get("revision") != revision
                or durable_checkpoint.get("task_id") != context["task_id"]
                or durable_checkpoint.get("owner_id") != context["owner_id"]
                or durable_checkpoint.get("agent_id") != context["agent_id"]
            ):
                raise RuntimeError(
                    "Final checkpoint readback did not match the expected "
                    f"identity/revision: {reason if not valid else 'revision or identity mismatch'}."
                )

            failure_stage = (
                "ACTION_JOURNAL_CALLBACK"
                if callback_failure_evidence
                else "UNRESOLVED_ACTION_STATE"
            )
            failure_type = (
                "ActionJournalPersistenceFailure"
                if callback_failure_evidence
                else "UnresolvedActionOutcome"
            )
            failure_message = (
                result.checkpoint_error
                or result.error
                or "Task stopped with an unresolved action outcome."
            )[:4096]

            created_marker = self.checkpoint_manager.create_failure_marker(
                context["task_id"],
                owner_id=context["owner_id"],
                agent_id=context["agent_id"],
                expected_revision=revision,
                failure_stage=failure_stage,
                failure_type=failure_type,
                failure_message=failure_message or "Unresolved action outcome.",
            )
            readback_marker = self.checkpoint_manager.load_failure_marker(
                context["task_id"],
                owner_id=context["owner_id"],
                agent_id=context["agent_id"],
            )
            if readback_marker != created_marker:
                raise RuntimeError("Failure marker durable readback mismatch.")
            marker_valid, marker_reason = (
                self.checkpoint_manager._validate_failure_marker(
                    readback_marker,
                    task_id=context["task_id"],
                    owner_id=context["owner_id"],
                    agent_id=context["agent_id"],
                )
            )
            if not marker_valid:
                raise RuntimeError(
                    "Failure marker readback validation failed: "
                    + str(marker_reason)
                )
            if (
                readback_marker.get("failed_checkpoint_revision") != revision
                or readback_marker.get("checkpoint_fingerprint")
                != self.checkpoint_manager._fingerprint(durable_checkpoint)
            ):
                raise RuntimeError("Failure marker checkpoint binding mismatch.")
            result.checkpoint_status = "ERROR"
            result.checkpoint_error = (
                "Durable failure marker created; manual reconciliation is required."
            )
            result.history.append({
                "stage": "GLOBAL_STOP",
                "status": "DURABLE_FAILURE_MARKER_CREATED",
                "checkpoint_revision": revision,
            })
        except Exception as exc:
            result.status = "ERROR"
            result.checkpoint_status = "ERROR"
            result.checkpoint_error = (
                f"Failure marker creation/readback failed: {exc}"
            )
            result.history.append({
                "stage": "GLOBAL_STOP",
                "status": "FAILURE_MARKER_CREATION_FAILED",
            })

    def _mark_memory_failure(self, result, stage, exc):
        result.memory_errors.append(f"{stage}: {exc}")
        result.status = "ERROR"

        failure_message = (
            f"Memory persistence failed during {stage}: {exc}"
        )
        if result.error:
            result.error = f"{result.error}; {failure_message}"
        else:
            result.error = failure_message

        if result.exception is None:
            result.exception = exc

        return False

    def _record_memory_start(self, result, request, owner_id, agent_id, task_id):
        integration = self.memory_integration
        if (
            integration is None
            or not integration._valid_owner_id(owner_id)
            or not integration._valid_agent_id(agent_id)
        ):
            return

        try:
            integration.start_task(
                request,
                owner_id=owner_id,
                agent_id=agent_id,
                task_id=task_id,
            )
        except Exception as exc:
            result.memory_errors.append(f"start_task: {exc}")
            raise

    def _record_memory_outcome(
        self, result, request, plan, owner_id, agent_id, task_id
    ):
        integration = self.memory_integration
        if (
            integration is None
            or not integration._valid_owner_id(owner_id)
            or not integration._valid_agent_id(agent_id)
        ):
            return True

        summary = {
            "status": result.status,
            "attempts": result.attempts,
            "error": result.error,
        }

        try:
            integration.record_episode(
                request,
                summary,
                owner_id=owner_id,
                agent_id=agent_id,
                task_id=task_id,
            )
        except Exception as exc:
            return self._mark_memory_failure(
                result, "record_episode", exc
            )

        if result.status == "SUCCESS" and isinstance(plan, list):
            # Store workflow shape only; never store file contents or typed text.
            procedure = {
                "request": request,
                "actions": [
                    {
                        "step": step.get("step", index),
                        "action": step.get("action"),
                    }
                    for index, step in enumerate(plan, start=1)
                    if isinstance(step, dict)
                ],
            }

            try:
                integration.record_procedure(
                    procedure,
                    owner_id=owner_id,
                    agent_id=agent_id,
                    task_id=task_id,
                )
            except Exception as exc:
                return self._mark_memory_failure(
                    result, "record_procedure", exc
                )

        # Terminal task status is written last.
        try:
            integration.finish_task(
                request,
                result.status,
                owner_id=owner_id,
                agent_id=agent_id,
                task_id=task_id,
            )
        except Exception as exc:
            return self._mark_memory_failure(
                result, "finish_task", exc
            )

        return True

    def _run_legacy(
        self,
        request: str,
        prepared_plan=None,
        execution_context=None,
        owner_id=None,
    ) -> ManagerResult:
        result = ManagerResult(status="STARTED", request=request)

        context = execution_context if isinstance(execution_context, dict) else {}
        context_user_id = context.get("user_id")

        if (
            owner_id is not None
            and context_user_id is not None
            and owner_id != context_user_id
        ):
            result.status = "ERROR"
            result.error = "Owner identity conflicts with execution context."
            return result

        execution_user_id = (
            context_user_id if context_user_id is not None else owner_id
        )
        executor_kwargs = (
            {"user_id": execution_user_id}
            if execution_user_id is not None
            else {}
        )

        try:
            if prepared_plan is None:
                result.plan = self._call(self.planner, request)
                planning_status = "completed"
            else:
                result.plan = prepared_plan
                planning_status = "provided"

            result.history.append({
                "stage": "PLANNING",
                "status": planning_status,
            })

            current_plan = result.plan

            for attempt in range(1, self.max_attempts + 1):
                result.attempts = attempt

                attempt_record = {
                    "attempt": attempt,
                    "plan": current_plan,
                    "execution_result": None,
                    "verification_result": None,
                    "verification_state": None,
                    "recovery_result": None,
                }
                result.attempt_history.append(attempt_record)

                if attempt > 1 and self.resume_executor is not None:
                    previous_attempt = result.attempt_history[-2]

                    result.execution_result = self._call(
                        self.resume_executor,
                        current_plan,
                        previous_attempt["plan"],
                        previous_attempt["execution_result"],
                        **executor_kwargs,
                    )
                    execution_mode = "resume_executor"
                else:
                    result.execution_result = self._call(
                        self.executor,
                        current_plan,
                        **executor_kwargs,
                    )
                    execution_mode = "executor"

                attempt_record["execution_result"] = result.execution_result
                attempt_record["execution_mode"] = execution_mode

                result.history.append({
                    "stage": "EXECUTION",
                    "attempt": attempt,
                    "mode": execution_mode,
                    "status": "completed",
                })

                result.verification_result = self._call(
                    self.verifier,
                    current_plan,
                    result.execution_result,
                )

                attempt_record["verification_result"] = (
                    result.verification_result
                )

                state = self._verification_state(
                    result.verification_result
                )
                attempt_record["verification_state"] = state

                result.history.append({
                    "stage": "VERIFICATION",
                    "attempt": attempt,
                    "status": state.lower(),
                })

                if state == "VERIFIED":
                    result.status = "SUCCESS"
                    return result

                if state == "UNCONFIRMED":
                    result.status = "UNCONFIRMED"
                    result.error = (
                        "Execution could not be independently verified. "
                        "Automatic retry was prevented."
                    )
                    return result

                if state == "SKIPPED":
                    result.status = "SKIPPED"
                    result.error = (
                        "One or more execution steps were skipped. "
                        "The request was not fully completed."
                    )
                    return result

                if attempt >= self.max_attempts:
                    break

                result.recovery_result = self._call(
                    self.recovery,
                    current_plan,
                    result.execution_result,
                    result.verification_result,
                )

                attempt_record["recovery_result"] = result.recovery_result

                result.history.append({
                    "stage": "RECOVERY",
                    "attempt": attempt,
                    "status": "completed",
                })

                if not self._retry_authorized_legacy(result.recovery_result):
                    result.status = "FAILED"
                    result.error = (
                        "Recovery did not explicitly authorize a retry."
                    )
                    return result

                current_plan = self._get_recovered_plan(
                    current_plan,
                    result.recovery_result,
                )

            result.status = "FAILED"
            result.error = "Maximum recovery attempts reached."
            return result

        except Exception as exc:
            result.status = "ERROR"
            result.error = str(exc)
            result.history.append({
                "stage": "MANAGER",
                "status": "error",
                "error": str(exc),
            })
            return result

    def run(
        self,
        request: str,
        prepared_plan=None,
        task_id=None,
        *,
        owner_id=None,
        agent_id=None,
        execution_context=None,
        require_existing_checkpoint=False,
    ) -> ManagerResult:
        if task_id is None:
            return self._run_legacy(
                request,
                prepared_plan=prepared_plan,
                execution_context=execution_context,
                owner_id=owner_id,
            )

        result = ManagerResult(status="STARTED", request=request)
        checkpoint_context = None
        callback_errors = []
        callback_failure_evidence = []
        action_journal_callback = None
        memory_start_failed = False

        # Strict identity validation must happen before planning,
        # checkpoint access, or execution.
        if task_id is not None:
            if self.checkpoint_manager is None:
                result.status = "ERROR"
                result.error = (
                    "Checkpointing requires a configured CheckpointManager."
                )
                return result

            try:
                self.checkpoint_manager._require_identity(
                    owner_id,
                    agent_id,
                )
            except (ValueError, TypeError) as exc:
                result.status = "ERROR"
                result.error = str(exc)
                result.checkpoint_status = "ERROR"
                result.checkpoint_error = str(exc)
                result.checkpoint_task_id = task_id
                return result

        try:
            if prepared_plan is None:
                result.plan = self._call(self.planner, request)
                planning_status = "completed"
            else:
                result.plan = prepared_plan
                planning_status = "provided"

            result.history.append({
                "stage": "PLANNING",
                "status": planning_status,
            })

            current_plan = result.plan

            if task_id is not None:
                result.checkpoint_task_id = task_id
                result.checkpoint_status = "INITIALIZING"

                checkpoint_context = self._start_checkpoint(
                    task_id,
                    request,
                    current_plan,
                    owner_id,
                    agent_id,
                    require_existing_checkpoint=require_existing_checkpoint,
                )

                result.checkpoint_status = "ACTIVE"

            try:
                self._record_memory_start(
                    result,
                    request,
                    owner_id,
                    agent_id,
                    task_id,
                )
            except Exception:
                memory_start_failed = True
                raise

            def checkpoint_callback(callback_plan, results_snapshot):
                if checkpoint_context is None:
                    return

                try:
                    if callback_plan != checkpoint_context["plan"]:
                        raise ValueError(
                            "Agent checkpoint plan changed during execution."
                        )

                    if not isinstance(results_snapshot, list):
                        raise ValueError(
                            "Agent checkpoint results must be a list."
                        )

                    checkpoint_context["results"] = list(results_snapshot)

                    self._save_checkpoint(
                        checkpoint_context,
                        stage="EXECUTING",
                        results=checkpoint_context["results"],
                    )

                except Exception as exc:
                    callback_errors.append(str(exc))
                    raise RuntimeError(
                        "Checkpoint persistence failed; execution stopped."
                    ) from exc

            def action_journal_callback(
                step_id,
                action,
                status,
                details=None,
            ):
                if checkpoint_context is None:
                    return

                callback_evidence = {
                    "step_id": str(step_id),
                    "action": str(action),
                    "status": status,
                    "stage": "callback_started",
                }
                try:
                    normalized_step_id = str(step_id)
                    normalized_action = str(action)

                    if details is None:
                        event_details = {}
                    elif isinstance(details, dict):
                        event_details = dict(details)
                    else:
                        raise ValueError(
                            "Action journal details must be a dictionary."
                        )

                    if status not in self.checkpoint_manager.JOURNAL_STATUSES:
                        raise ValueError(
                            "Unsupported action journal status."
                        )

                    callback_evidence["stage"] = "manifest_load_started"
                    current_manifest = (
                        self.checkpoint_manager.load_task_manifest(
                            checkpoint_context["task_id"],
                            owner_id=checkpoint_context["owner_id"],
                            agent_id=checkpoint_context["agent_id"],
                            expected_revision=checkpoint_context[
                                "manifest_revision"
                            ],
                            expected_sha256=checkpoint_context[
                                "manifest_sha256"
                            ],
                        )
                    )

                    if current_manifest is None:
                        raise RuntimeError(
                            "Task Manifest is missing."
                        )

                    if (
                        current_manifest.get("plan_fingerprint")
                        != checkpoint_context["plan_fingerprint"]
                    ):
                        raise RuntimeError(
                            "Manifest plan fingerprint changed."
                        )

                    current_events = (
                        self.checkpoint_manager.load_action_journal(
                            checkpoint_context["task_id"],
                            owner_id=checkpoint_context["owner_id"],
                            agent_id=checkpoint_context["agent_id"],
                        )
                    )

                    if current_events != checkpoint_context["journal_events"]:
                        raise RuntimeError(
                            "Journal changed outside the active execution context."
                        )

                    manifest_steps = current_manifest.get("steps")
                    if not isinstance(manifest_steps, dict):
                        raise ValueError(
                            "Manifest steps are invalid."
                        )

                    manifest_step = manifest_steps.get(
                        normalized_step_id
                    )

                    if not isinstance(manifest_step, dict):
                        raise ValueError(
                            "Action step is missing from the Manifest."
                        )

                    if manifest_step.get("action") != normalized_action:
                        raise ValueError(
                            "Action does not match the Manifest step."
                        )

                    manifest_step["status"] = status

                    evidence_key = (
                        "pre_execution_evidence"
                        if status in {
                            "IN_PROGRESS",
                            "BLOCKED",
                            "SKIPPED",
                        }
                        else "post_execution_evidence"
                    )

                    existing_evidence = manifest_step.get(evidence_key)

                    if existing_evidence is None:
                        existing_evidence = {}

                    if not isinstance(existing_evidence, dict):
                        raise ValueError(
                            "Manifest evidence field is invalid."
                        )

                    updated_evidence = dict(existing_evidence)
                    evidence_history = updated_evidence.get(
                        "journal_events",
                        [],
                    )

                    if not isinstance(evidence_history, list):
                        raise ValueError(
                            "Manifest evidence history is invalid."
                        )

                    updated_evidence["journal_events"] = (
                        list(evidence_history)
                        + [{
                            "status": status,
                            "details": event_details,
                        }]
                    )

                    manifest_step[evidence_key] = updated_evidence

                    callback_evidence["stage"] = "manifest_save_started"
                    updated_manifest = (
                        self.checkpoint_manager.save_task_manifest(
                            checkpoint_context["task_id"],
                            checkpoint_context["plan_fingerprint"],
                            manifest_steps,
                            owner_id=checkpoint_context["owner_id"],
                            agent_id=checkpoint_context["agent_id"],
                            expected_revision=checkpoint_context[
                                "manifest_revision"
                            ],
                        )
                    )

                    callback_evidence["stage"] = "manifest_saved"
                    next_revision = updated_manifest["revision"]
                    next_sha256 = (
                        self.checkpoint_manager._manifest_fingerprint(
                            updated_manifest
                        )
                    )

                    callback_evidence["stage"] = "journal_append_started"
                    appended_event = (
                        self.checkpoint_manager.append_action_event(
                            task_id=checkpoint_context["task_id"],
                            step_id=normalized_step_id,
                            action=normalized_action,
                            status=status,
                            owner_id=checkpoint_context["owner_id"],
                            agent_id=checkpoint_context["agent_id"],
                            manifest_revision=next_revision,
                            manifest_sha256=next_sha256,
                            details=event_details,
                        )
                    )

                    callback_evidence["stage"] = "journal_appended"
                    # Update in-memory context only after durable journal append.
                    checkpoint_context["manifest_revision"] = next_revision
                    checkpoint_context["manifest_sha256"] = next_sha256
                    checkpoint_context["journal_events"] = (
                        current_events + [appended_event]
                    )
                    checkpoint_context["journal_step_states"][
                        normalized_step_id
                    ] = status
                    callback_evidence["stage"] = "context_updated"

                except Exception as exc:
                    callback_failure_evidence.append(dict(callback_evidence))
                    callback_errors.append(
                        f"Action journal persistence failed: {exc}"
                    )
                    raise RuntimeError(
                        "Action journal persistence failed; "
                        "the action must not continue."
                    ) from exc

            current_resume_state = (
                checkpoint_context.get("resume_state")
                if checkpoint_context is not None
                else None
            )

            attempt_limit = 1  # M3C global fail-stop; never auto-retry actions.
            for attempt in range(1, attempt_limit + 1):
                result.attempts = attempt

                attempt_record = {
                    "attempt": attempt,
                    "plan": current_plan,
                    "execution_result": None,
                    "verification_result": None,
                    "verification_state": None,
                    "recovery_result": None,
                }
                result.attempt_history.append(attempt_record)

                if checkpoint_context is not None:
                    result.execution_result = self._call(
                        self.checkpoint_executor,
                        current_plan,
                        current_resume_state,
                        checkpoint_callback,
                        execution_context,
                        action_journal_callback,
                    )
                    execution_mode = "checkpoint_executor"

                    if isinstance(result.execution_result, list):
                        checkpoint_context["results"] = list(
                            result.execution_result
                        )

                    current_resume_state = {
                        "plan": current_plan,
                        "results": list(checkpoint_context["results"]),
                        "journal_step_states": dict(
                            checkpoint_context["journal_step_states"]
                        ),
                        "journal_events": list(
                            checkpoint_context["journal_events"]
                        ),
                    }

                elif attempt > 1 and self.resume_executor is not None:
                    previous_attempt = result.attempt_history[-2]

                    result.execution_result = self._call(
                        self.resume_executor,
                        current_plan,
                        previous_attempt["plan"],
                        previous_attempt["execution_result"],
                    )
                    execution_mode = "resume_executor"

                else:
                    if execution_context is None:
                        result.execution_result = self._call(
                            self.executor,
                            current_plan,
                        )
                    else:
                        if not isinstance(execution_context, dict):
                            raise ValueError(
                                "Execution context must be a dictionary."
                            )
                        result.execution_result = self._call(
                            self.executor,
                            current_plan,
                            **execution_context,
                        )
                    execution_mode = "executor"

                attempt_record["execution_result"] = result.execution_result
                attempt_record["execution_mode"] = execution_mode

                if callback_errors:
                    result.status = "ERROR"
                    result.error = (
                        "Checkpoint persistence failed during execution. "
                        "The task result may be incomplete; automatic retry "
                        "and success reporting were stopped."
                    )
                    result.checkpoint_status = "ERROR"
                    result.checkpoint_error = "; ".join(callback_errors)
                    result.history.append({
                        "stage": "CHECKPOINT",
                        "status": "error",
                        "error": result.checkpoint_error,
                    })
                    break

                # Journal state is authoritative. Generic verification
                # must not override reconciliation or fail-stop states.
                if checkpoint_context is not None:
                    journal_states = checkpoint_context.get(
                        "journal_step_states"
                    )

                    if not isinstance(journal_states, dict):
                        result.status = "ERROR"
                        result.error = (
                            "Authoritative Journal state is unavailable. "
                            "Execution success was not accepted."
                        )
                        result.history.append({
                            "stage": "GLOBAL_STOP",
                            "status": "invalid_journal_state",
                        })
                        break

                    execution_items = (
                        result.execution_result
                        if isinstance(result.execution_result, list)
                        else []
                    )

                    has_reconciliation_marker = any(
                        isinstance(item, dict)
                        and item.get("verification_status")
                            == "NEEDS_RECONCILIATION"
                        for item in execution_items
                    )

                    unresolved_states = {
                        "IN_PROGRESS",
                        "ACTION_COMPLETED",
                    }

                    if any(
                        state in unresolved_states
                        for state in journal_states.values()
                    ):
                        plan_by_id = {
                            str(step.get("step", index)): step
                            for index, step in enumerate(current_plan, start=1)
                            if isinstance(step, dict)
                        }

                        try:
                            for unresolved_id, unresolved_status in list(
                                journal_states.items()
                            ):
                                if unresolved_status not in unresolved_states:
                                    continue

                                unresolved_step = plan_by_id.get(unresolved_id)

                                if not isinstance(unresolved_step, dict):
                                    raise ValueError(
                                        "Unresolved Journal step is absent "
                                        "from the active plan."
                                    )

                                action_journal_callback(
                                    unresolved_id,
                                    unresolved_step["action"],
                                    "NEEDS_RECONCILIATION",
                                    {
                                        "reason": (
                                            "Manager detected an unresolved "
                                            "execution state after executor "
                                            "return."
                                        )
                                    },
                                )

                        except Exception as exc:
                            result.status = "ERROR"
                            result.error = (
                                "Could not persist reconciliation state: "
                                f"{exc}"
                            )
                            result.history.append({
                                "stage": "GLOBAL_STOP",
                                "status": "reconciliation_persistence_error",
                            })
                            break

                    states = set(journal_states.values())

                    stop_status = None
                    stop_reason = None

                    if (
                        has_reconciliation_marker
                        or "NEEDS_RECONCILIATION" in states
                    ):
                        stop_status = "NEEDS_RECONCILIATION"
                        stop_reason = (
                            "Execution is ambiguous or independent resume "
                            "verification failed. Manual reconciliation "
                            "is required; automatic retry is prohibited."
                        )
                    elif "FAILED" in states or "BLOCKED" in states:
                        stop_status = "FAILED"
                        stop_reason = (
                            "Journal records a failed or blocked step. "
                            "Global fail-stop prevents further execution."
                        )
                    elif "UNCONFIRMED" in states:
                        stop_status = "UNCONFIRMED"
                        stop_reason = (
                            "Journal records an unconfirmed action. "
                            "Automatic retry is prohibited."
                        )
                    elif "SKIPPED" in states:
                        stop_status = "SKIPPED"
                        stop_reason = (
                            "Journal records a skipped step. "
                            "The task is incomplete."
                        )
                    elif "PENDING" in states:
                        stop_status = "UNCONFIRMED"
                        stop_reason = (
                            "One or more planned steps remain PENDING. "
                            "The task cannot be reported as successful."
                        )
                    elif states - {"VERIFIED"}:
                        stop_status = "ERROR"
                        stop_reason = (
                            "Journal contains an unsupported state. "
                            "Execution success was not accepted."
                        )

                    if stop_status is not None:
                        result.status = stop_status
                        result.error = stop_reason
                        result.history.append({
                            "stage": "GLOBAL_STOP",
                            "status": stop_status.lower(),
                            "reason": stop_reason,
                        })
                        break

                result.history.append({
                    "stage": "EXECUTION",
                    "attempt": attempt,
                    "mode": execution_mode,
                    "status": "completed",
                })

                result.verification_result = self._call(
                    self.verifier,
                    current_plan,
                    result.execution_result,
                )

                attempt_record["verification_result"] = (
                    result.verification_result
                )

                state = self._verification_state(
                    result.verification_result
                )
                attempt_record["verification_state"] = state

                result.history.append({
                    "stage": "VERIFICATION",
                    "attempt": attempt,
                    "status": state.lower(),
                })

                if state == "VERIFIED":
                    result.status = "SUCCESS"
                    break

                if state == "UNCONFIRMED":
                    result.status = "UNCONFIRMED"
                    result.error = (
                        "Execution could not be independently verified. "
                        "Automatic retry was prevented."
                    )
                    break

                if state == "SKIPPED":
                    result.status = "SKIPPED"
                    result.error = (
                        "One or more execution steps were skipped. "
                        "The request was not fully completed."
                    )
                    break

                if state == "FAILED":
                    result.status = "FAILED"
                    result.error = (
                        "Execution verification failed. Global fail-stop "
                        "policy prevents recovery and automatic retry."
                    )
                    result.history.append({
                        "stage": "GLOBAL_STOP",
                        "status": "failed_verification",
                    })
                    break

                if attempt >= self.max_attempts:
                    result.status = "FAILED"
                    result.error = "Maximum recovery attempts reached."
                    break

                result.recovery_result = self._call(
                    self.recovery,
                    current_plan,
                    result.execution_result,
                    result.verification_result,
                )

                attempt_record["recovery_result"] = result.recovery_result

                result.history.append({
                    "stage": "RECOVERY",
                    "attempt": attempt,
                    "status": "completed",
                })

                if not self._retry_authorized(
                    result.recovery_result,
                    current_plan,
                ):
                    result.status = "FAILED"
                    result.error = (
                        "Automatic retry was blocked. Every plan step must "
                        "explicitly declare retry_safe=True, and the recovery "
                        "result must explicitly authorize a safe retry."
                    )
                    result.history.append({
                        "stage": "RECOVERY",
                        "status": "retry_blocked_not_explicitly_safe",
                    })
                    break

                recovered_plan = self._get_recovered_plan(
                    current_plan,
                    result.recovery_result,
                )

                if not isinstance(recovered_plan, list) or not all(
                    isinstance(step, dict) for step in recovered_plan
                ):
                    result.status = "FAILED"
                    result.error = (
                        "Recovery proposed an invalid plan. Automatic retry stopped."
                    )
                    break

                if recovered_plan != current_plan:
                    result.status = "FAILED"
                    result.error = (
                        "Recovery proposed a changed plan. Automatic retry "
                        "with a modified plan is blocked; the revised plan "
                        "requires a fresh validation and approval."
                    )
                    result.history.append({
                        "stage": "RECOVERY",
                        "status": "stopped_plan_changed",
                    })
                    break

                current_plan = recovered_plan

            final_checkpoint = self._finalize_checkpoint(
                result, checkpoint_context
            )

            if callback_errors:
                result.checkpoint_status = "ERROR"
                result.checkpoint_error = "; ".join(callback_errors)
                if result.status == "SUCCESS":
                    result.status = "ERROR"
                    result.error = (
                        "Execution verification succeeded, but checkpoint "
                        "persistence failed. The task cannot be reported as "
                        "fully successful."
                    )
                # Persist the downgraded ERROR state before marker creation.
                final_checkpoint = self._finalize_checkpoint(
                    result, checkpoint_context
                )
            if result.checkpoint_status == "ERROR" and result.status == "SUCCESS":
                result.status = "ERROR"
                result.error = (
                    "Execution verification succeeded, but the final checkpoint "
                    "could not be saved."
                )

            if not self._record_memory_outcome(
                result,
                request,
                result.plan,
                owner_id,
                agent_id,
                task_id,
            ):
                # Memory failed after the first checkpoint finalization.
                # Persist the downgraded ERROR state as a new revision.
                final_checkpoint = self._finalize_checkpoint(
                    result, checkpoint_context
                )

            if final_checkpoint is None and checkpoint_context is not None:
                # No marker may be created without a confirmed final save.
                pass
            else:
                self._create_failure_marker_if_required(
                    result,
                    checkpoint_context,
                    callback_failure_evidence,
                )

            return result

        except Exception as exc:
            result.status = "ERROR"
            result.error = str(exc)
            result.exception = exc
            result.history.append({
                "stage": "MANAGER",
                "status": "error",
                "error": str(exc),
            })

            # An executor/verifier exception may leave a durable
            # IN_PROGRESS or ACTION_COMPLETED Journal state. Reconcile
            # only while the journal callback is still healthy.
            if (
                checkpoint_context is not None
                and not callback_errors
                and callable(action_journal_callback)
            ):
                journal_states = checkpoint_context.get(
                    "journal_step_states", {}
                )
                unresolved_states = {
                    "IN_PROGRESS",
                    "ACTION_COMPLETED",
                }

                unresolved_items = [
                    (step_id, state)
                    for step_id, state in journal_states.items()
                    if state in unresolved_states
                ]

                if unresolved_items:
                    try:
                        active_plan = checkpoint_context.get("plan")
                        if not isinstance(active_plan, list):
                            raise ValueError(
                                "Checkpoint plan is unavailable for "
                                "exception reconciliation."
                            )

                        plan_by_id = {
                            str(step.get("step", index)): step
                            for index, step in enumerate(
                                active_plan, start=1
                            )
                            if isinstance(step, dict)
                        }

                        for unresolved_id, unresolved_status in unresolved_items:
                            unresolved_step = plan_by_id.get(unresolved_id)

                            if not isinstance(unresolved_step, dict):
                                raise ValueError(
                                    "Unresolved Journal step is absent "
                                    "from the checkpoint plan."
                                )

                            unresolved_action = unresolved_step.get("action")
                            if not isinstance(unresolved_action, str):
                                raise ValueError(
                                    "Unresolved Journal action is invalid."
                                )

                            action_journal_callback(
                                unresolved_id,
                                unresolved_action,
                                "NEEDS_RECONCILIATION",
                                {
                                    "reason": (
                                        "Manager caught an exception while "
                                        "the action outcome was unresolved."
                                    ),
                                    "exception_type": type(exc).__name__,
                                },
                            )

                        result.status = "NEEDS_RECONCILIATION"
                        result.history.append({
                            "stage": "GLOBAL_STOP",
                            "status": "NEEDS_RECONCILIATION",
                            "reason": (
                                "Executor or verification raised an "
                                "exception while a Journal action was "
                                "unresolved. Automatic retry is prohibited."
                            ),
                        })

                    except Exception as reconciliation_exc:
                        result.status = "ERROR"
                        result.checkpoint_status = "ERROR"
                        result.checkpoint_error = (
                            "Exception reconciliation failed: "
                            f"{reconciliation_exc}"
                        )
                        result.history.append({
                            "stage": "GLOBAL_STOP",
                            "status": "reconciliation_persistence_error",
                        })

            final_checkpoint = self._finalize_checkpoint(
                result, checkpoint_context
            )

            if callback_errors:
                result.checkpoint_status = "ERROR"
                result.checkpoint_error = "; ".join(callback_errors)
                final_checkpoint = self._finalize_checkpoint(
                    result, checkpoint_context
                )

            if not memory_start_failed:
                if not self._record_memory_outcome(
                    result,
                    request,
                    result.plan,
                    owner_id,
                    agent_id,
                    task_id,
                ):
                    # Preserve the memory failure in a newer ERROR checkpoint.
                    final_checkpoint = self._finalize_checkpoint(
                        result, checkpoint_context
                    )

            if final_checkpoint is not None:
                self._create_failure_marker_if_required(
                    result,
                    checkpoint_context,
                    callback_failure_evidence,
                )

            return result

    def run_prepared_plan(
        self,
        request: str,
        plan,
        task_id=None,
        *,
        owner_id=None,
        agent_id=None,
        execution_context=None,
        require_existing_checkpoint=False,
    ) -> ManagerResult:
        """Execute an already prepared plan without invoking the planner."""

        if plan is None:
            result = ManagerResult(status="ERROR", request=request)
            result.error = "A prepared plan is required."
            return result

        return self.run(
            request,
            prepared_plan=plan,
            task_id=task_id,
            owner_id=owner_id,
            agent_id=agent_id,
            execution_context=execution_context,
            require_existing_checkpoint=require_existing_checkpoint,
        )

    @staticmethod
    def _verification_state(value):
        if value is True:
            return "VERIFIED"

        if not isinstance(value, dict):
            return "UNCONFIRMED"

        status = str(value.get("status", "")).strip().upper()
        if status in {"FAILED", "ERROR", "BLOCKED"}:
            return "FAILED"
        if status in {"UNCONFIRMED", "UNKNOWN", "PENDING"}:
            return "UNCONFIRMED"
        if status == "SKIPPED":
            return "SKIPPED"

        if value.get("verified") is True:
            return "VERIFIED"
        if value.get("verified") is False:
            return "FAILED"
        return "UNCONFIRMED"

    @staticmethod
    def _plan_is_explicitly_retry_safe(plan):
        """
        Require an explicit retry_safe=True declaration on every step.

        Missing or malformed metadata is treated as unsafe. This deliberately
        defaults to no automatic retries for existing plans.
        """
        return (
            isinstance(plan, list)
            and bool(plan)
            and all(
                isinstance(step, dict)
                and step.get("retry_safe") is True
                for step in plan
            )
        )

    @staticmethod
    def _retry_authorized_legacy(recovery_result):
        return (
            isinstance(recovery_result, dict)
            and recovery_result.get("retry") is True
        )

    @staticmethod
    def _retry_authorized(recovery_result, plan=None):
        return (
            isinstance(recovery_result, dict)
            and recovery_result.get("retry") is True
            and Manager._plan_is_explicitly_retry_safe(plan)
        )

    @staticmethod
    def _get_recovered_plan(current_plan, recovery_result):
        if isinstance(recovery_result, dict):
            return recovery_result.get(
                "plan",
                recovery_result.get("updated_plan", current_plan),
            )

        return current_plan
