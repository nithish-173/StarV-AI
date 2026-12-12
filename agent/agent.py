
from agent.command_parser import CommandParser
from agent.verifier import ActionVerifier
from agent.task_runner import TaskRunner
from agent.build_approval import BuildApproval
from security.security_manager import SecurityManager
from security.authorization_policy import AuthorizationPolicy

from tools.application_executor import ApplicationExecutor
from tools.computer_control import ComputerControl
from tools.file_manager import FileManager
from tools.project_builder import ProjectBuilder
from tools.project_type_detector import ProjectTypeDetector


class StarVAgent:

    def __init__(self, ai, permission_manager, security_manager=None):

        self.ai = ai
        self.permission_manager = permission_manager
        self.security_manager = (
            security_manager
            if security_manager is not None
            else SecurityManager()
        )
        self.authorization_policy = AuthorizationPolicy(
            self.security_manager,
            self.permission_manager,
        )

        self.parser = CommandParser()
        self.verifier = ActionVerifier()

        self.executor = ApplicationExecutor()
        self.computer = ComputerControl()

        self.files = FileManager()

        self.project_builder = ProjectBuilder(
            self.files
        )

        self.type_detector = ProjectTypeDetector()

        self.task_runner = TaskRunner()

        # =====================================================
        # BUILD APPROVAL
        # =====================================================

        self.build_approval = BuildApproval()

    # =========================================================
    # UNDERSTAND
    # =========================================================

    def understand(self, command):

        return self.parser.parse(
            command
        )

    # =========================================================
    # PLAN
    # =========================================================

    def plan(self, command):

        parsed = self.parser.parse(
            command
        )

        intent = parsed["intent"]

        # =====================================================
        # OPEN AND TYPE
        # =====================================================

        if intent == "open_and_type":

            return [
                {
                    "step": 1,
                    "action": "open_application",
                    "application": parsed["application"]
                },
                {
                    "step": 2,
                    "action": "wait",
                    "seconds": 2
                },
                {
                    "step": 3,
                    "action": "type_text",
                    "text": parsed["text"]
                }
            ]

        # =====================================================
        # OPEN APPLICATION
        # =====================================================

        if intent == "open_application":

            return [
                {
                    "step": 1,
                    "action": "open_application",
                    "application": parsed["application"]
                }
            ]

        # =====================================================
        # =====================================================
        # ANDROID APPLICATION OPEN
        # =====================================================

        if intent == "open_android_application":

            return [
                {
                    "step": 1,
                    "action": "open_android_application",
                    "application": parsed["application"],
                    "device_slot": parsed["device_slot"]
                }
            ]

        # =====================================================
        # ANDROID APPLICATION CLOSE
        # =====================================================

        if intent == "close_android_application":

            return [
                {
                    "step": 1,
                    "action": "close_android_application",
                    "application": parsed["application"],
                    "device_slot": parsed["device_slot"]
                }
            ]
        # TYPE TEXT
        # =====================================================

        if intent == "type_text":

            return [
                {
                    "step": 1,
                    "action": "type_text",
                    "text": parsed["text"]
                }
            ]

        # =====================================================
        # PRESS KEY
        # =====================================================

        if intent == "press_key":

            return [
                {
                    "step": 1,
                    "action": "press_key",
                    "key": parsed["key"]
                }
            ]

        # =====================================================
        # CREATE PROJECT
        # =====================================================

        if intent == "create_project":

            detected_type = self.type_detector.detect(
                command
            )

            project_type = detected_type["type"]

            return [
                {
                    "step": 1,
                    "action": "create_project",
                    "name": parsed["name"],
                    "type": project_type
                }
            ]

        # =====================================================
        # CREATE FOLDER
        # =====================================================

        if intent == "create_folder":

            return [
                {
                    "step": 1,
                    "action": "create_folder",
                    "path": parsed["path"]
                }
            ]

        # =====================================================
        # CREATE FILE
        # =====================================================

        if intent == "create_file":

            return [
                {
                    "step": 1,
                    "action": "create_file",
                    "path": parsed["path"]
                }
            ]

        # =====================================================
        # WRITE FILE
        # =====================================================

        if intent == "write_file":

            return [
                {
                    "step": 1,
                    "action": "write_file",
                    "path": parsed["path"],
                    "content": parsed["content"]
                }
            ]

        # =====================================================
        # READ FILE
        # =====================================================

        if intent == "read_file":

            return [
                {
                    "step": 1,
                    "action": "read_file",
                    "path": parsed["path"]
                }
            ]

        # =====================================================
        # RUN PYTHON
        # =====================================================

        if intent == "run_python":

            return [
                {
                    "step": 1,
                    "action": "run_python",
                    "path": parsed["path"]
                }
            ]

        # =====================================================
        # UNKNOWN
        # =====================================================

        return [
            {
                "step": 1,
                "action": "understand",
                "command": command
            }
        ]

    # =========================================================
    # BUILD APPROVAL
    # =========================================================

    def request_build_approval(self):

        return self.build_approval.request_approval()

    def approve_build(self):

        return self.build_approval.approve()

    def reject_build(self):

        return self.build_approval.reject()

    def request_build_changes(self, changes):

        return self.build_approval.request_changes(
            changes
        )

    def can_build(self):

        return self.build_approval.can_build()

    def get_build_status(self):

        return self.build_approval.get_status()

    # =========================================================
    # CHECK PERMISSIONS
    # =========================================================

    def check_permissions(self, plan):
        return self.authorization_policy.authorize_plan(plan)

    def execute(
        self,
        plan,
        user_id=None,
        android_device_manager=None,
        progress_callback=None,
        resume_state=None,
        checkpoint_callback=None,
        approved_task_context=None,
        action_journal_callback=None,
    ):

        def _emit_progress(stage, message, details=None):
            if not callable(progress_callback):
                return

            try:
                progress_callback(stage, message, details or {})
            except Exception:
                # Progress reporting must never interrupt execution.
                pass

        # -----------------------------------------------------
        def _emit_checkpoint():
            if not callable(checkpoint_callback):
                return

            try:
                checkpoint_callback(plan, list(results))
            except Exception as exc:
                # A failed checkpoint must stop subsequent side effects.
                raise RuntimeError(
                    "Checkpoint persistence failed; execution stopped."
                ) from exc

        def _emit_action_event(step_id, action, status, details=None):
            if not callable(action_journal_callback):
                return
            try:
                action_journal_callback(
                    step_id, action, status, details or {}
                )
            except Exception as exc:
                raise RuntimeError(
                    "Action journal persistence failed; execution stopped."
                ) from exc

        # Permission Check
        # -----------------------------------------------------

        permission_check = self.check_permissions(
            plan
        )

        if not permission_check["allowed"]:

            return [
                {
                    "status": "blocked",
                    "reason": permission_check["reason"]
                }
            ]

        # -----------------------------------------------------
        # -----------------------------------------------------
        # ANDROID EXECUTION CONTEXT CHECK
        # -----------------------------------------------------

        android_actions = {
            "open_android_application",
            "close_android_application",
        }

        contains_android_action = any(
            isinstance(step, dict)
            and step.get("action") in android_actions
            for step in plan
        )

        if contains_android_action:
            if (
                user_id is None
                or isinstance(user_id, bool)
                or android_device_manager is None
            ):
                return [{
                    "status": "blocked",
                    "reason": (
                        "Android execution requires an authenticated "
                        "user and an authorized device manager."
                    ),
                }]
        # Build Approval Check
        # -----------------------------------------------------

        contains_project_creation = any(
            step.get("action") == "create_project"
            for step in plan
        )

        if contains_project_creation:
            # API-approved execution may bypass the legacy in-memory
            # approval only when the authenticated API layer supplies
            # a task context after validating ownership and claiming it.
            api_task_approved = (
                isinstance(approved_task_context, dict)
                and user_id is not None
                and not isinstance(user_id, bool)
                and approved_task_context.get("owner_id") == user_id
                and isinstance(approved_task_context.get("approval_id"), str)
                and bool(approved_task_context.get("approval_id").strip())
                and approved_task_context.get("status") == "executing"
            )

            if not api_task_approved and not self.build_approval.can_build():
                return [
                    {
                        "status": "waiting_for_approval",
                        "reason": (
                            "Project build requires "
                            "user approval."
                        ),
                        "build_status": self.build_approval.get_status()
                    }
                ]

        # -----------------------------------------------------
        # Execute
        # -----------------------------------------------------

        results = []
        step_states = {}

        # -----------------------------------------------------
        # PREVIOUS ATTEMPT: VALIDATE RESUMABLE RESULTS
        # -----------------------------------------------------

        previous_steps = {}
        previous_results = {}

        if isinstance(resume_state, dict):
            previous_plan = resume_state.get("plan")
            previous_execution = resume_state.get("results")

            if isinstance(previous_plan, list) and isinstance(
                previous_execution, list
            ):
                for previous_index, previous_step in enumerate(
                    previous_plan, start=1
                ):
                    if not isinstance(previous_step, dict):
                        continue

                    previous_id = str(
                        previous_step.get("step", previous_index)
                    )
                    previous_steps[previous_id] = previous_step

                for previous_result in previous_execution:
                    if not isinstance(previous_result, dict):
                        continue

                    previous_id = previous_result.get("step_id")
                    if previous_id is not None:
                        previous_results[str(previous_id)] = previous_result

        total_steps = len(plan)

        # Checkpointed execution requires authoritative Journal state.
        journal_step_states = None

        if callable(action_journal_callback):
            if not isinstance(resume_state, dict):
                raise ValueError(
                    "Checkpoint resume state is missing; execution blocked."
                )

            supplied_states = resume_state.get("journal_step_states")

            if not isinstance(supplied_states, dict):
                raise ValueError(
                    "Authoritative Journal step states are missing."
                )

            expected_step_ids = []

            for expected_index, expected_step in enumerate(plan, start=1):
                if not isinstance(expected_step, dict):
                    raise ValueError("Execution plan contains an invalid step.")

                expected_id = str(
                    expected_step.get("step", expected_index)
                )
                expected_step_ids.append(expected_id)

            if len(expected_step_ids) != len(set(expected_step_ids)):
                raise ValueError("Execution plan contains duplicate step IDs.")

            if set(supplied_states.keys()) != set(expected_step_ids):
                raise ValueError(
                    "Journal step IDs do not exactly match the execution plan."
                )

            allowed_journal_states = {
                "PENDING",
                "IN_PROGRESS",
                "ACTION_COMPLETED",
                "VERIFIED",
                "FAILED",
                "UNCONFIRMED",
                "NEEDS_RECONCILIATION",
                "BLOCKED",
                "SKIPPED",
            }

            for supplied_id, supplied_status in supplied_states.items():
                if (
                    not isinstance(supplied_id, str)
                    or not isinstance(supplied_status, str)
                    or supplied_status not in allowed_journal_states
                ):
                    raise ValueError(
                        "Journal contains an unknown or invalid step state."
                    )

            journal_step_states = dict(supplied_states)

        for step_index, step in enumerate(plan, start=1):

            action = step["action"]
            step_id = str(step.get("step", step_index))

            journal_status = (
                journal_step_states.get(step_id)
                if journal_step_states is not None
                else None
            )

            if journal_status in {"IN_PROGRESS", "ACTION_COMPLETED"}:
                _emit_action_event(
                    step_id,
                    action,
                    "NEEDS_RECONCILIATION",
                    {
                        "reason": (
                            "Resume found an ambiguous prior execution state. "
                            "Automatic replay is prohibited."
                        )
                    },
                )

                results.append({
                    "status": "blocked",
                    "action": action,
                    "step": step_index,
                    "step_id": step_id,
                    "verified": False,
                    "verification_status": "NEEDS_RECONCILIATION",
                    "reason": (
                        "Prior execution is ambiguous. Reconciliation is "
                        "required before any retry."
                    ),
                })
                return results

            if journal_status in {
                "NEEDS_RECONCILIATION",
                "FAILED",
                "UNCONFIRMED",
                "BLOCKED",
                "SKIPPED",
            }:
                results.append({
                    "status": "blocked",
                    "action": action,
                    "step": step_index,
                    "step_id": step_id,
                    "verified": False,
                    "verification_status": journal_status,
                    "reason": (
                        "Journal state requires a global stop. "
                        "Automatic execution is prohibited."
                    ),
                })
                return results

            # Dependencies must be verified before considering a resumed
            # result. Preserve terminal VERIFIED Journal history: it cannot
            # legally transition to SKIPPED.
            dependencies = step.get("depends_on", [])
            if not isinstance(dependencies, (list, tuple, set)):
                dependencies = [dependencies]

            blocked_dependencies = [
                str(dependency)
                for dependency in dependencies
                if step_states.get(str(dependency)) != "VERIFIED"
            ]

            if blocked_dependencies:
                if journal_status == "VERIFIED":
                    results.append({
                        "status": "blocked",
                        "action": action,
                        "step": step_index,
                        "step_id": step_id,
                        "verified": False,
                        "verification_status": "NEEDS_RECONCILIATION",
                        "reason": (
                            "A previously VERIFIED step has an unmet "
                            "dependency during resume. Terminal Journal "
                            "history was preserved."
                        ),
                    })
                    return results

                skipped_result = {
                    "status": "skipped",
                    "action": action,
                    "step": step_index,
                    "step_id": step_id,
                    "verified": False,
                    "verification_status": "SKIPPED",
                    "skipped_due_to": blocked_dependencies,
                    "verification_reason": (
                        "One or more explicit dependencies were not verified."
                    ),
                }

                results.append(skipped_result)
                step_states[step_id] = "SKIPPED"
                _emit_action_event(
                    step_id, action, "SKIPPED",
                    {"reason": "Dependency was not verified."},
                )
                _emit_checkpoint()
                return results

            # Reuse only an unchanged step whose old result passes
            # independent verification again.
            previous_step = previous_steps.get(step_id)
            previous_result = previous_results.get(step_id)

            resumable_actions = {
                "create_folder",
                "create_file",
                "write_file",
            }

            if (
                (journal_step_states is None or journal_status == "VERIFIED")
                and action in resumable_actions
                and isinstance(previous_step, dict)
                and previous_step == step
                and isinstance(previous_result, dict)
            ):
                try:
                    previous_verification = self.verifier.verify(
                        action,
                        previous_result,
                        expected_content=(
                            step.get("content")
                            if action == "write_file"
                            else None
                        ),
                    )
                except Exception:
                    previous_verification = {"verified": False}

                if (
                    isinstance(previous_verification, dict)
                    and previous_verification.get("verified") is True
                ):
                    resumed_result = dict(previous_result)
                    resumed_result["resumed"] = True
                    resumed_result["verification_status"] = "VERIFIED"
                    resumed_result["verified"] = True
                    resumed_result["step_id"] = step_id

                    results.append(resumed_result)
                    _emit_checkpoint()
                    step_states[step_id] = "VERIFIED"

                    _emit_progress(
                        "action_resumed",
                        f"Reused verified step: {action}",
                        {
                            "action": action,
                            "step": step_index,
                            "total_steps": total_steps,
                            "resumed": True,
                        },
                    )
                    continue

            if journal_status == "VERIFIED":
                results.append({
                    "status": "blocked",
                    "action": action,
                    "step": step_index,
                    "step_id": step_id,
                    "verified": False,
                    "verification_status": "NEEDS_RECONCILIATION",
                    "reason": (
                        "Journal says VERIFIED, but the prior result is "
                        "missing, changed, unsupported, or failed independent "
                        "verification. Terminal Journal history was preserved."
                    ),
                })
                return results

            # Revalidate authorization immediately before each side effect.
            # This catches permission/security changes made after the initial
            # whole-plan check while the task was running.
            step_permission_check = self.check_permissions([step])

            if not step_permission_check.get("allowed") is True:
                blocked_result = {
                    "status": "blocked",
                    "action": action,
                    "step": step_index,
                    "step_id": step_id,
                    "verified": False,
                    "verification_status": "FAILED",
                    "reason": step_permission_check.get(
                        "reason",
                        "Action is no longer authorized.",
                    ),
                }

                results.append(blocked_result)
                step_states[step_id] = "FAILED"
                _emit_action_event(
                    step_id, action, "BLOCKED",
                    {"reason": blocked_result["reason"]},
                )
                _emit_checkpoint()

                _emit_progress(
                    "action_blocked",
                    f"Blocked {action}: authorization no longer valid",
                    {
                        "action": action,
                        "step": step_index,
                        "total_steps": total_steps,
                        "reason": blocked_result["reason"],
                    },
                )
                return results

            _emit_action_event(step_id, action, "IN_PROGRESS")

            _emit_progress(
                "action_started",
                f"Executing {action}",
                {
                    "action": action,
                    "step": step_index,
                    "total_steps": total_steps,
                },
            )

            # =================================================
            # OPEN APPLICATION
            # =================================================

            if action in {
                "open_android_application",
                "close_android_application",
            }:

                try:
                    application = step.get("application")

                    if not isinstance(application, str):
                        raise ValueError("Invalid Android application.")

                    application = application.strip().lower()

                    target_device = (
                        android_device_manager.resolve_target_device(
                            user_id,
                            step.get("device_slot"),
                        )
                    )

                    if action == "open_android_application":
                        result = android_device_manager.open_application(
                            user_id,
                            target_device["device_id"],
                            application,
                        )
                    else:
                        result = android_device_manager.close_application(
                            user_id,
                            target_device["device_id"],
                            application,
                        )

                except Exception as exc:
                    result = {
                        "status": "error",
                        "action": action,
                        "message": (
                            "Android application execution failed safely."
                        ),
                        "error_type": type(exc).__name__,
                    }

            elif action == "open_application":

                result = self.executor.open_application(
                    step["application"]
                )

            # =================================================
            # WAIT
            # =================================================

            elif action == "wait":

                self.computer.wait(
                    step.get("seconds", 2)
                )

                result = {
                    "status": "success",
                    "action": "wait"
                }

            # =================================================
            # TYPE TEXT
            # =================================================

            elif action == "type_text":

                self.computer.type_text(
                    step["text"]
                )

                result = {
                    "status": "success",
                    "action": "type_text"
                }

            # =================================================
            # PRESS KEY
            # =================================================

            elif action == "press_key":

                self.computer.press_key(
                    step["key"]
                )

                result = {
                    "status": "success",
                    "action": "press_key",
                    "key": step["key"]
                }

            # =================================================
            # CREATE PROJECT
            # =================================================

            elif action == "create_project":

                result = self.project_builder.create_project(
                    step["name"],
                    step["type"]
                )

            # =================================================
            # CREATE FOLDER
            # =================================================

            elif action == "create_folder":

                result = self.files.create_folder(
                    step["path"]
                )

            # =================================================
            # CREATE FILE
            # =================================================

            elif action == "create_file":

                result = self.files.create_file(
                    step["path"]
                )

            # =================================================
            # WRITE FILE
            # =================================================

            elif action == "write_file":

                result = self.files.write_file(
                    step["path"],
                    step["content"]
                )

            # =================================================
            # READ FILE
            # =================================================

            elif action == "read_file":

                result = self.files.read_file(
                    step["path"]
                )

            # =================================================
            # RUN PYTHON
            # =================================================

            elif action == "run_python":

                task_result = (
                    self.task_runner.run_python_task(
                        step["path"]
                    )
                )

                if task_result["status"] == "success":

                    result = {
                        "status": "success",
                        "action": "run_python",
                        "path": task_result["path"],
                        "output": task_result["output"],
                        "return_code": (
                            task_result["return_code"]
                        )
                    }

                else:

                    result = {
                        "status": "error",
                        "action": "run_python",
                        "path": task_result.get(
                            "path"
                        ),
                        "output": task_result.get(
                            "output",
                            ""
                        ),
                        "message": task_result.get(
                            "error",
                            "Python execution failed."
                        ),
                        "return_code": task_result.get(
                            "return_code",
                            -1
                        )
                    }

            # =================================================
            # UNKNOWN ACTION
            # =================================================

            else:

                result = {
                    "status": "error",
                    "message": (
                        f"Unknown action: {action}"
                    )
                }

            _emit_action_event(
                step_id,
                action,
                "ACTION_COMPLETED",
                {"executor_status": result.get("status")
                 if isinstance(result, dict) else "unknown"},
            )

            # =================================================
            # VERIFICATION
            # =================================================

            verification = self.verifier.verify(
                action,
                result,
                expected_content=(
                    step.get("content")
                    if action == "write_file"
                    else None
                )
            )

            result["verified"] = (
                verification["verified"]
            )

            result["verification_reason"] = (
                verification["reason"]
            )

            is_verified = verification["verified"]

            if is_verified:
                verification_status = "VERIFIED"
            elif (
                verification.get("outcome") == "failed"
                or result.get("status") in {"error", "blocked"}
            ):
                verification_status = "FAILED"
            else:
                verification_status = "UNCONFIRMED"

            result["verification_status"] = verification_status
            result["step_id"] = step_id
            step_states[step_id] = verification_status

            results.append(result)
            _emit_action_event(
                step_id,
                action,
                verification_status,
                {"verified": bool(is_verified)},
            )
            _emit_checkpoint()

            _emit_progress(
                "action_completed" if is_verified else "action_failed",
                (
                    f"Completed {action}"
                    if is_verified
                    else f"Verification failed for {action}"
                ),
                {
                    "action": action,
                    "step": step_index,
                    "total_steps": total_steps,
                    "verified": is_verified,
                    "verification_reason": verification["reason"],
                },
            )

            # Global fail-stop: stop after every non-verified step.
            if verification_status != "VERIFIED":
                return results

        return results


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    print("STARV AGENT: READY")


PersonalAIAgent = StarVAgent
