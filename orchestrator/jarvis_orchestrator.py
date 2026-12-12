import re
import uuid

from agent.manager import Manager
from agent.checkpoint_manager import CheckpointManager
from agent.memory_integration import MemoryIntegration

from orchestrator.agent_registry import (
    validate_agent_id,
    is_agent_available,
    authorize_agent_plan,
)

from orchestrator.self_development_engine import SelfDevelopmentEngine


ANDROID_ACTIONS = {
    "open_android_application",
    "close_android_application",
}


def _plan_contains_android_action(plan):
    """Return True when a plan contains an Android device action."""
    return any(
        isinstance(step, dict) and step.get("action") in ANDROID_ACTIONS
        for step in plan
    )


class JarvisOrchestrator:
    """Central request router for the existing StarV components."""

    ACTION_INTENTS = {
        "open_and_type",
        "open_application",
        "type_text",
        "press_key",
        "create_project",
        "create_folder",
        "create_file",
        "write_file",
        "read_file",
        "run_python",
        "open_android_application",
        "close_android_application",
    }

    def __init__(self, ai, agent=None, memory_identity_verifier=None):
        if ai is None:
            raise ValueError("A StarV instance is required.")

        existing_agent = getattr(ai, "agent", None)

        if existing_agent is None:
            raise ValueError("The supplied StarV instance has no agent.")

        if agent is None:
            agent = existing_agent

        if agent is not existing_agent:
            raise ValueError(
                "JARVIS must reuse the existing StarV agent instance."
            )

        self.ai = ai
        self.agent = agent

        self.checkpoint_manager = CheckpointManager()
        self.memory_integration = MemoryIntegration(
            identity_verifier=memory_identity_verifier
        )

        self.manager = Manager(
            executor=self.agent.execute,
            verifier=self._verify_manager_execution,
            max_attempts=1,
            checkpoint_manager=self.checkpoint_manager,
            checkpoint_executor=self._execute_checkpointed_plan,
            memory_integration=self.memory_integration,
        )

        self.self_development_engine = SelfDevelopmentEngine()

    def _build_answer_kwargs(
        self,
        message,
        recent_history=None,
        conversation_context=None,
        owner_id=None,
        agent_id="main_chat",
    ):
        """Build conversation arguments with owner- and agent-scoped memory."""

        answer_kwargs = {
            "recent_history": recent_history,
        }

        if conversation_context is not None:
            answer_kwargs["conversation_context"] = conversation_context

        memory_integration = getattr(self, "memory_integration", None)

        if memory_integration is None:
            return answer_kwargs

        if not memory_integration._valid_owner_id(owner_id):
            return answer_kwargs

        memory_sections = []

        for memory_type in (
            "semantic",
            "episodic",
            "procedural",
            "preferences",
            "working",
        ):
            entries = memory_integration.recall(
                memory_type,
                message,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            for entry in entries[:3]:
                content = entry.get("content")
                if content is None:
                    continue

                memory_sections.append(
                    f"[{memory_type}] {content!r}"
                )

        if memory_sections:
            answer_kwargs["memory_context"] = "\n".join(memory_sections)

        return answer_kwargs

    def _execute_checkpointed_plan(
        self,
        plan,
        resume_state,
        checkpoint_callback,
        execution_context=None,
        action_journal_callback=None,
    ):
        """Execute a checkpointed plan with validated runtime context."""

        allowed_context_keys = {
            "user_id",
            "android_device_manager",
            "progress_callback",
            "approved_task_context",
        }
        runtime_context = {}

        if execution_context is not None:
            if not isinstance(execution_context, dict):
                raise ValueError("Execution context must be a dictionary.")

            unknown_keys = set(execution_context) - allowed_context_keys
            if unknown_keys:
                raise ValueError(
                    "Unsupported execution context keys: "
                    + ", ".join(sorted(unknown_keys))
                )

            runtime_context = dict(execution_context)

        return self.agent.execute(
            plan,
            resume_state=resume_state,
            checkpoint_callback=checkpoint_callback,
            action_journal_callback=action_journal_callback,
            **runtime_context,
        )

    def _response(self, status, route, message, data=None):
        return {
            "status": status,
            "route": route,
            "message": message,
            "data": data,
        }

    def _attach_task_id(self, response, task_id):
        """Attach the action task ID without changing response semantics."""

        if not isinstance(response, dict) or task_id is None:
            return response

        response = dict(response)
        data = response.get("data")

        if isinstance(data, dict):
            data = dict(data)
        else:
            data = {"result": data}

        data["task_id"] = task_id
        response["data"] = data

        return response

    def _verify_manager_execution(self, plan, execution_result):
        """Verify Agent execution output using standardized step states."""

        if isinstance(execution_result, dict):
            items = [execution_result]
        elif isinstance(execution_result, list) and execution_result:
            items = execution_result
        else:
            return {"status": "UNCONFIRMED"}

        states = []

        for item in items:
            if not isinstance(item, dict):
                return {"status": "UNCONFIRMED"}

            status = str(item.get("status", "")).strip().lower()
            verification_status = str(
                item.get("verification_status", "")
            ).strip().upper()

            if status == "waiting_for_approval":
                return {"status": "UNCONFIRMED"}

            if verification_status == "SKIPPED" or status == "skipped":
                states.append("SKIPPED")
                continue

            if verification_status in {
                "UNCONFIRMED", "UNKNOWN", "PENDING"
            }:
                states.append("UNCONFIRMED")
                continue

            if (
                status in {"failed", "error", "blocked"}
                or verification_status in {"FAILED", "ERROR", "BLOCKED"}
            ):
                states.append("FAILED")
                continue

            if item.get("verified") is not True:
                states.append("FAILED" if verification_status == "FAILED"
                              else "UNCONFIRMED")
                continue

            if status != "success":
                states.append("UNCONFIRMED")
                continue

            if verification_status not in {"", "VERIFIED"}:
                states.append("UNCONFIRMED")
                continue

            states.append("VERIFIED")

        if "FAILED" in states:
            return {"status": "FAILED", "verified": False}

        if "UNCONFIRMED" in states:
            return {"status": "UNCONFIRMED"}

        if "SKIPPED" in states:
            return {"status": "SKIPPED"}

        return {"status": "VERIFIED", "verified": True}

    def _normalize_action_result(self, result):
        """Classify execution results without assuming unknown results succeeded."""

        if isinstance(result, dict):
            if result.get("allowed") is False:
                return self._response(
                    "blocked",
                    "action",
                    result.get("reason", "Action permission denied."),
                    result,
                )

            status = result.get("status")

            if status == "waiting_for_approval":
                return self._response(
                    "waiting_for_approval",
                    "action",
                    result.get("reason", "User approval is required."),
                    result,
                )

            if status == "blocked":
                return self._response(
                    "blocked",
                    "action",
                    result.get("reason", "Action blocked."),
                    result,
                )

            if status in {"error", "failed"}:
                return self._response(
                    "error",
                    "action",
                    result.get("message", "Action execution failed."),
                    result,
                )

            if status == "success" and result.get("verified") is True:
                return self._response(
                    "success",
                    "action",
                    "Action completed and verified.",
                    result,
                )

            return self._response(
                "error",
                "action",
                "The execution result could not be confirmed as successful.",
                result,
            )

        if isinstance(result, list):
            if not result:
                return self._response(
                    "error",
                    "action",
                    "The agent returned no execution results.",
                    result,
                )

            for item in result:
                if not isinstance(item, dict):
                    return self._response(
                        "error",
                        "action",
                        "The agent returned an invalid execution result.",
                        result,
                    )

                status = item.get("status")

                if status == "waiting_for_approval":
                    return self._response(
                        "waiting_for_approval",
                        "action",
                        item.get("reason", "User approval is required."),
                        result,
                    )

                if status == "blocked" or item.get("allowed") is False:
                    return self._response(
                        "blocked",
                        "action",
                        item.get("reason", "Action permission denied."),
                        result,
                    )

                if status in {"error", "failed"}:
                    return self._response(
                        "error",
                        "action",
                        item.get("message", "Action execution failed."),
                        result,
                    )

                if status != "success" or item.get("verified") is not True:
                    return self._response(
                        "error",
                        "action",
                        "An action was not confirmed as successfully verified.",
                        result,
                    )

            return self._response(
                "success",
                "action",
                "All actions completed and were verified.",
                result,
            )

        return self._response(
            "error",
            "action",
            "The agent returned an unsupported execution result.",
            result,
        )

    def prepare_request(
        self,
        message,
        recent_history=None,
        conversation_context=None,
        agent_id="main_chat",
        owner_id=None,
    ):
        """Prepare a request without executing actions."""

        if not isinstance(message, str) or not message.strip():
            return self._response("error", "none", "Please enter a message.")

        message = message.strip()

        try:
            validate_agent_id(agent_id)
        except ValueError as exc:
            return self._response("error", "agent", str(exc))

        if not is_agent_available(agent_id):
            return self._response(
                "blocked",
                "agent",
                f"{agent_id} is currently unavailable.",
            )

        if self._is_self_development_request(message):
            return self.run_self_development_from_instruction(message)

        try:
            parsed = self.agent.understand(message)

            if not isinstance(parsed, dict):
                return self._response(
                    "error",
                    "understanding",
                    "The agent returned an invalid intent result.",
                    parsed,
                )

            intent = parsed.get("intent", "unknown")

            if intent not in self.ACTION_INTENTS:
                answer_kwargs = self._build_answer_kwargs(
                    message,
                    recent_history=recent_history,
                    conversation_context=conversation_context,
                    owner_id=owner_id,
                    agent_id=agent_id,
                )

                answer = self.ai.answer(message, **answer_kwargs)

                if not isinstance(answer, str) or not answer.strip():
                    return self._response(
                        "error",
                        "conversation",
                        "The AI did not produce a usable response.",
                    )

                return self._response("success", "conversation", answer)

            plan = self.agent.plan(message)

            if not isinstance(plan, list) or not plan:
                return self._response(
                    "error",
                    "action",
                    "The agent could not create a valid action plan.",
                    plan,
                )

            capability = authorize_agent_plan(agent_id, plan)

            if not capability["allowed"]:
                return self._response(
                    "blocked",
                    "agent_capability",
                    capability["reason"],
                    {
                        "agent_id": agent_id,
                        "intent": intent,
                        "capability": capability,
                    },
                )

            return self._response(
                "pending_approval",
                "action",
                "The action plan is ready and requires user approval.",
                {
                    "agent_id": agent_id,
                    "intent": intent,
                    "plan": plan,
                },
            )

        except Exception as exc:
            return self._response(
                "error",
                "orchestrator",
                "JARVIS could not prepare the request safely.",
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )

    def handle_request(
        self,
        message,
        recent_history=None,
        conversation_context=None,
        agent_id="main_chat",
        task_id=None,
        owner_id=None,
    ):
        """Route a user request to conversation or the existing action agent."""

        if not isinstance(message, str) or not message.strip():
            return self._response(
                "error",
                "none",
                "Please enter a message.",
            )

        message = message.strip()

        if owner_id is not None and (
            isinstance(owner_id, bool)
            or not isinstance(owner_id, int)
            or owner_id <= 0
        ):
            return self._response(
                "error",
                "identity",
                "The authenticated owner identity is invalid.",
            )

        try:
            validate_agent_id(agent_id)
        except ValueError as exc:
            return self._response("error", "agent", str(exc))

        if not is_agent_available(agent_id):
            return self._response(
                "blocked",
                "agent",
                f"{agent_id} is currently unavailable.",
            )

        if self._is_self_development_request(message):
            return self.run_self_development_from_instruction(message)

        try:
            parsed = self.agent.understand(message)

            if not isinstance(parsed, dict):
                return self._response(
                    "error",
                    "understanding",
                    "The agent returned an invalid intent result.",
                    parsed,
                )

            intent = parsed.get("intent", "unknown")

            if intent not in self.ACTION_INTENTS:
                answer_kwargs = self._build_answer_kwargs(
                    message,
                    recent_history=recent_history,
                    conversation_context=conversation_context,
                    owner_id=owner_id,
                    agent_id=agent_id,
                )

                answer = self.ai.answer(message, **answer_kwargs)

                if not isinstance(answer, str) or not answer.strip():
                    return self._response(
                        "error",
                        "conversation",
                        "The AI did not produce a usable response.",
                    )

                return self._response(
                    "success",
                    "conversation",
                    answer,
                )

            plan = self.agent.plan(message)

            if not isinstance(plan, list) or not plan:
                return self._response(
                    "error",
                    "action",
                    "The agent could not create a valid action plan.",
                    plan,
                )

            capability = authorize_agent_plan(agent_id, plan)

            if not capability["allowed"]:
                return self._response(
                    "blocked",
                    "agent_capability",
                    capability["reason"],
                    {
                        "agent_id": agent_id,
                        "capability": capability,
                    },
                )

            # Legacy direct execution has no trusted Android device-manager
            # provider. Android actions must use the authenticated approval API.
            if _plan_contains_android_action(plan):
                return self._response(
                    "blocked",
                    "android",
                    "Android actions must use the authenticated approved-task "
                    "execution path.",
                    {
                        "required_path": "/api/approvals/{approval_id}/execute",
                        "reason": "No trusted Android device manager is available "
                        "to the legacy direct execution path.",
                    },
                )

            if owner_id is None:
                return self._response(
                    "blocked",
                    "identity",
                    "An authenticated owner identity is required for action execution.",
                )

            # A supplied task_id means explicit resume. Never silently
            # convert a failed resume into a new task.
            require_existing_checkpoint = task_id is not None

            if task_id is None:
                task_id = uuid.uuid4().hex
            else:
                if (
                    not isinstance(task_id, str)
                    or not CheckpointManager.TASK_ID_PATTERN.fullmatch(
                        task_id
                    )
                ):
                    return self._response(
                        "error",
                        "resume",
                        "The supplied resume Task ID is invalid.",
                    )

                resume_checkpoint = self.checkpoint_manager.load_for_resume(
                    task_id,
                    message,
                    plan,
                    owner_id=owner_id,
                    agent_id=agent_id,
                )

                if resume_checkpoint is None:
                    return self._attach_task_id(
                        self._response(
                            "blocked",
                            "resume",
                            "Resume rejected: the checkpoint, owner, "
                            "agent, request, or exact plan did not match.",
                        ),
                        task_id,
                    )

            execution_context = {"user_id": owner_id}

            manager_result = self.manager.run_prepared_plan(
                message,
                plan,
                task_id=task_id,
                owner_id=owner_id,
                agent_id=agent_id,
                execution_context=execution_context,
                require_existing_checkpoint=require_existing_checkpoint,
            )

            if manager_result.status == "SUCCESS":
                return self._attach_task_id(
                    self._normalize_action_result(
                        manager_result.execution_result
                    ),
                    task_id,
                )

            raw_result = manager_result.execution_result
            normalized_result = self._normalize_action_result(raw_result)

            # Preserve approval and permission responses from the Agent.
            if normalized_result["status"] in {
                "waiting_for_approval",
                "blocked",
            }:
                return self._attach_task_id(
                    normalized_result,
                    task_id,
                )

            messages = {
                "FAILED": "One or more actions failed verification.",
                "UNCONFIRMED": (
                    "Execution could not be independently verified."
                ),
                "SKIPPED": (
                    "One or more execution steps were skipped. "
                    "The request was not fully completed."
                ),
                "ERROR": "The Manager encountered an execution error.",
            }

            return self._attach_task_id(
                self._response(
                    "error",
                    "action",
                    messages.get(
                    manager_result.status,
                    "The action execution was not confirmed.",
                ),
                {
                    "manager_status": manager_result.status,
                    "manager_error": manager_result.error,
                    "attempts": manager_result.attempts,
                    "execution_result": raw_result,
                    "verification_result": manager_result.verification_result,
                },
                ),
                task_id,
            )

        except Exception as exc:
            return self._attach_task_id(
                self._response(
                    "error",
                    "orchestrator",
                    "JARVIS could not complete the request safely.",
                    {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                ),
                task_id,
            )

    @staticmethod
    def _is_self_development_request(message):
        normalized = str(message or "").strip().lower()
        if not normalized:
            return False
        if any(
            phrase in normalized
            for phrase in (
                "self development",
                "self-development",
                "self update",
                "self-update",
            )
        ):
            return True
        if re.match(
            r"^(?:start|run|begin|prepare|open)\s+(?:the\s+)?(?:project\s+)?(?:update|self[- ]development|ast\s+inspection)\b",
            normalized,
        ):
            return True
        if re.match(
            r"^(?:update|upgrade)\s+(?:instruction|instructions|process|project|starv|code|ui|component|module)\b",
            normalized,
        ):
            return True
        return False

    @staticmethod
    def _extract_target_files_from_instruction(instruction):
        raw_candidates = re.findall(
            r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.(?:py|jsx|js|css|json|md|pt|jsonl)|[A-Za-z0-9_.-]+\.(?:py|jsx|js|css|json|md|pt|jsonl)",
            str(instruction or "").replace("\\", "/"),
        )
        matched = []
        seen = set()
        for candidate in raw_candidates:
            normalized = candidate.lstrip("./")
            if normalized and normalized not in seen:
                seen.add(normalized)
                matched.append(normalized)
        return matched

    def run_self_development_from_instruction(self, instruction, max_files=1000):
        """Run JARVIS read-only self-development inspect + plan safely from conversation."""
        cleaned = str(instruction or "").strip()
        if not cleaned:
            return self._response(
                "error",
                "self_development",
                "Self-development instruction cannot be empty.",
            )

        if getattr(self, "self_development_engine", None) is None:
            self.self_development_engine = SelfDevelopmentEngine()

        matched_targets = self._extract_target_files_from_instruction(cleaned)
        inspect_resp = self.inspect_self_development_project(max_files=max_files)
        if inspect_resp.get("status") == "error":
            return inspect_resp

        plan_resp = self.prepare_self_development_plan(
            request=cleaned,
            target_files=matched_targets,
        )
        if plan_resp.get("status") == "blocked":
            blocked_data = dict(plan_resp.get("data") or {})
            blocked_data["spoken_summary"] = (
                "Self-development update was blocked because the instruction targets protected files."
            )
            return self._response(
                "blocked",
                "self_development",
                blocked_data["spoken_summary"],
                blocked_data,
            )
        if plan_resp.get("status") == "error":
            return plan_resp

        inspect_data = inspect_resp.get("data") or {}
        file_count = inspect_data.get("python_files_inspected", 0)
        spoken_summary = (
            f"Self-development update started for: {cleaned}. "
            f"Inspected {file_count} Python files with {len(matched_targets)} targeted path(s) ready for review."
        )
        return self._response(
            "success",
            "self_development",
            spoken_summary,
            {
                "status": "started",
                "auto_started": True,
                "voice_instruction": cleaned,
                "matched_targets": matched_targets,
                "inspection": {
                    "python_files_inspected": file_count,
                    "syntax_errors": inspect_data.get("syntax_errors", []),
                    "protected_files_found": inspect_data.get(
                        "protected_files_found", []
                    ),
                },
                "plan": plan_resp.get("data"),
                "spoken_summary": spoken_summary,
            },
        )

    def inspect_self_development_project(self, max_files=1000):
        """Inspect the Personal-AI project without modifying or executing files."""

        try:
            result = self.self_development_engine.inspect_project(
                max_files=max_files
            )
            return self._response(
                "success",
                "self_development",
                "Read-only project inspection completed.",
                result,
            )
        except Exception as exc:
            return self._response(
                "error",
                "self_development",
                "Project inspection failed safely.",
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )

    def prepare_self_development_plan(self, request, target_files=None):
        """Prepare a reviewable development plan without applying changes."""

        try:
            result = self.self_development_engine.create_plan(
                request=request,
                target_files=target_files,
            )

            if result.get("status") == "blocked":
                return self._response(
                    "blocked",
                    "self_development",
                    result.get("message", "The requested plan was blocked."),
                    result,
                )

            return self._response(
                "success",
                "self_development",
                "Draft plan prepared. No project changes were applied.",
                result,
            )
        except Exception as exc:
            return self._response(
                "error",
                "self_development",
                "Plan preparation failed safely.",
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
