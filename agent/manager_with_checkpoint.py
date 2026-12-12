import hashlib

from agent.manager import Manager
from agent.checkpoint_manager import CheckpointManager


class CheckpointedManager(Manager):
    """Manager with owner-bound V3 checkpoints."""

    def __init__(
        self,
        planner=None,
        executor=None,
        verifier=None,
        recovery=None,
        max_attempts=3,
        checkpoint_manager=None,
    ):
        self.checkpoint_manager = (
            checkpoint_manager
            if checkpoint_manager is not None
            else CheckpointManager()
        )

        super().__init__(
            planner=planner,
            executor=executor,
            verifier=verifier,
            recovery=recovery,
            max_attempts=max_attempts,
            checkpoint_manager=self.checkpoint_manager,
        )

    def _save_checkpoint(
        self,
        task_id,
        request,
        stage,
        completed_steps,
        pending_steps,
        plan,
        execution_state,
        owner_id,
        agent_id,
    ):
        return self.checkpoint_manager.save(
            task_id=task_id,
            request=request,
            stage=stage,
            completed_steps=completed_steps,
            pending_steps=pending_steps,
            plan=plan,
            execution_state=execution_state,
            owner_id=owner_id,
            agent_id=agent_id,
        )

    @staticmethod
    def _plan_step_ids(plan):
        """Return the V3 checkpoint identifiers for a validated plan."""
        if not isinstance(plan, list) or not all(
            isinstance(step, dict) for step in plan
        ):
            raise ValueError(
                "Checkpointing requires a list of dictionary plan steps."
            )

        step_ids = [
            str(step.get("step", index))
            for index, step in enumerate(plan, start=1)
        ]

        if len(step_ids) != len(set(step_ids)):
            raise ValueError("Plan contains duplicate step identifiers.")

        return step_ids

    def _save_aggregate_checkpoint(
        self,
        *,
        task_id,
        request,
        stage,
        plan,
        owner_id,
        agent_id,
        verified=False,
        extra_state=None,
    ):
        """
        Persist valid V3 progress without inventing per-step executor results.

        The legacy executor returns one aggregate result for the entire plan.
        Until step-level execution evidence exists, all steps remain pending;
        only a VERIFIED whole-plan result may mark the complete plan done.
        """
        step_ids = self._plan_step_ids(plan)
        completed_steps = step_ids if verified else []
        pending_steps = [] if verified else step_ids

        execution_state = {
            "plan": plan,
            "results": [],
            "execution_mode": "aggregate",
            "step_level_resume_supported": False,
        }
        if isinstance(extra_state, dict):
            execution_state["manager_state"] = extra_state

        return self._save_checkpoint(
            task_id=task_id,
            request=request,
            stage=stage,
            completed_steps=completed_steps,
            pending_steps=pending_steps,
            plan=plan,
            execution_state=execution_state,
            owner_id=owner_id,
            agent_id=agent_id,
        )

    def run(
        self,
        request: str,
        task_id: str = None,
        *,
        owner_id=None,
        agent_id=None,
    ):
        result = {
            "status": "STARTED",
            "request": request,
            "task_id": task_id,
            "attempts": 0,
            "history": [],
        }

        # Validate identity before task ID generation, planning,
        # checkpoint access, or any execution side effect.
        try:
            self.checkpoint_manager._require_identity(
                owner_id,
                agent_id,
            )
        except (ValueError, TypeError) as exc:
            result["status"] = "ERROR"
            result["error"] = str(exc)
            result["checkpoint_error"] = str(exc)
            return result

        if task_id is None:
            digest = hashlib.sha256(
                request.encode("utf-8")
            ).hexdigest()[:16]
            task_id = f"task_{digest}"

        result["task_id"] = task_id

        current_plan = None
 
        try:
            current_plan = self._call(self.planner, request)
            result["plan"] = current_plan

            result["history"].append({
                "stage": "PLANNING",
                "status": "completed",
            })

            self._save_aggregate_checkpoint(
                task_id=task_id,
                request=request,
                stage="PLANNING_COMPLETE",
                plan=current_plan,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            for attempt in range(1, self.max_attempts + 1):
                result["attempts"] = attempt

                execution_result = self._call(
                    self.executor,
                    current_plan,
                )
                result["execution_result"] = execution_result

                result["history"].append({
                    "stage": "EXECUTION",
                    "attempt": attempt,
                    "status": "completed",
                })

                self._save_aggregate_checkpoint(
                    task_id=task_id,
                    request=request,
                    stage="EXECUTION_COMPLETE",
                    plan=current_plan,
                    owner_id=owner_id,
                    agent_id=agent_id,
                    extra_state={"attempt": attempt},
                )

                verification_result = self._call(
                    self.verifier,
                    current_plan,
                    execution_result,
                )
                result["verification_result"] = verification_result

                state = self._verification_state(verification_result)

                result["history"].append({
                    "stage": "VERIFICATION",
                    "attempt": attempt,
                    "status": state.lower(),
                })

                self._save_aggregate_checkpoint(
                    task_id=task_id,
                    request=request,
                    stage=(
                        "VERIFICATION_COMPLETE"
                        if state == "VERIFIED"
                        else f"VERIFICATION_{state}"
                    ),
                    plan=current_plan,
                    owner_id=owner_id,
                    agent_id=agent_id,
                    verified=(state == "VERIFIED"),
                    extra_state={
                        "attempt": attempt,
                        "verification_status": state,
                    },
                )

                if state == "VERIFIED":
                    result["status"] = "SUCCESS"
                    return result

                if state == "UNCONFIRMED":
                    result["status"] = "UNCONFIRMED"
                    result["error"] = (
                        "Execution could not be independently verified. "
                        "Automatic retry was prevented."
                    )
                    return result

                if state == "SKIPPED":
                    result["status"] = "SKIPPED"
                    result["error"] = (
                        "Execution was skipped. Global fail-stop applied."
                    )
                    return result

                if attempt >= self.max_attempts:
                    result["status"] = "FAILED"
                    result["error"] = "Maximum recovery attempts reached."
                    return result

                recovery_result = self._call(
                    self.recovery,
                    current_plan,
                    execution_result,
                    verification_result,
                )
                result["recovery_result"] = recovery_result

                result["history"].append({
                    "stage": "RECOVERY",
                    "attempt": attempt,
                    "status": "completed",
                })

                retry_authorized = self._retry_authorized(
                    recovery_result,
                    current_plan,
                )

                recovered_plan = self._get_recovered_plan(
                    current_plan,
                    recovery_result,
                )

                plan_changed = recovered_plan != current_plan
                if plan_changed:
                    retry_authorized = False

                self._save_aggregate_checkpoint(
                    task_id=task_id,
                    request=request,
                    stage="RECOVERY_COMPLETE",
                    plan=current_plan,
                    owner_id=owner_id,
                    agent_id=agent_id,
                    extra_state={
                        "attempt": attempt,
                        "retry_authorized": retry_authorized,
                        "plan_changed": plan_changed,
                    },
                )

                if plan_changed:
                    result["status"] = "FAILED"
                    result["error"] = (
                        "Recovery proposed a changed plan. Automatic retry "
                        "with a modified plan is blocked; the revised plan "
                        "requires fresh validation and approval."
                    )
                    result["history"].append({
                        "stage": "RECOVERY",
                        "status": "retry_blocked_plan_changed",
                    })
                    return result

                if not retry_authorized:
                    result["status"] = "FAILED"
                    result["error"] = (
                        "Automatic retry was blocked. Every plan step must "
                        "explicitly declare retry_safe=True, and the recovery "
                        "result must explicitly authorize a safe retry."
                    )
                    result["history"].append({
                        "stage": "RECOVERY",
                        "status": "retry_blocked_not_explicitly_safe",
                    })
                    return result

                current_plan = recovered_plan
                result["plan"] = current_plan

            result["status"] = "FAILED"
            return result

        except Exception as exc:
            result["status"] = "ERROR"
            result["error"] = str(exc)

            result["history"].append({
                "stage": "MANAGER",
                "status": "error",
                "error": str(exc),
            })

            try:
                if current_plan is None:
                    raise ValueError(
                        "No valid plan is available for a V3 checkpoint."
                    )

                self._save_aggregate_checkpoint(
                    task_id=task_id,
                    request=request,
                    stage="ERROR",
                    plan=current_plan,
                    owner_id=owner_id,
                    agent_id=agent_id,
                    extra_state={
                        "error": str(exc),
                        "history": result["history"],
                    },
                )
            except Exception as checkpoint_exc:
                result["checkpoint_error"] = str(checkpoint_exc)

            return result

    def resume(
        self,
        task_id,
        *,
        owner_id=None,
        agent_id=None,
    ):
        try:
            self.checkpoint_manager._require_identity(
                owner_id,
                agent_id,
            )

            failure_marker = self.checkpoint_manager.load_failure_marker(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )
            if failure_marker is not None:
                return {
                    "status": "NEEDS_RECONCILIATION",
                    "task_id": task_id,
                    "failure_marker": failure_marker,
                    "error": (
                        "Resume blocked by a durable failure marker. "
                        "Manual reconciliation is required."
                    ),
                }

            checkpoint = self.checkpoint_manager.load(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

        except (ValueError, TypeError) as exc:
            return {
                "status": "ERROR",
                "task_id": task_id,
                "error": str(exc),
            }

        if checkpoint is None:
            return {
                "status": "NOT_FOUND",
                "task_id": task_id,
                "error": "No checkpoint found.",
            }

        return {
            "status": "RESUME_READY",
            "task_id": task_id,
            "checkpoint": checkpoint,
            "message": (
                "Checkpoint loaded. Pending-stage execution "
                "is not yet implemented."
            ),
        }

    @staticmethod
    def _call(component, *args):
        if component is None:
            raise RuntimeError("Manager component is not configured.")
        return component(*args)

    @staticmethod
    def _is_verified(value):
        return Manager._verification_state(value) == "VERIFIED"

    @staticmethod
    def _get_recovered_plan(current_plan, recovery_result):
        return Manager._get_recovered_plan(
            current_plan,
            recovery_result,
        )


def create_checkpointed_manager(
    planner=None,
    executor=None,
    verifier=None,
    recovery=None,
    max_attempts=3,
    checkpoint_manager=None,
):
    return CheckpointedManager(
        planner=planner,
        executor=executor,
        verifier=verifier,
        recovery=recovery,
        max_attempts=max_attempts,
        checkpoint_manager=checkpoint_manager,
    )
