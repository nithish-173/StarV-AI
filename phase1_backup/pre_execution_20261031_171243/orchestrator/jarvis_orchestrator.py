class JarvisOrchestrator:
    """Central request router for the existing Personal-AI components."""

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
    }

    def __init__(self, ai, agent=None):
        if ai is None:
            raise ValueError("A PersonalAI instance is required.")

        existing_agent = getattr(ai, "agent", None)

        if existing_agent is None:
            raise ValueError("The supplied PersonalAI instance has no agent.")

        if agent is None:
            agent = existing_agent

        if agent is not existing_agent:
            raise ValueError(
                "JARVIS must reuse the existing PersonalAI agent instance."
            )

        self.ai = ai
        self.agent = agent

    def _response(self, status, route, message, data=None):
        return {
            "status": status,
            "route": route,
            "message": message,
            "data": data,
        }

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

    def handle_request(self, message, recent_history=None):
        """Route a user request to conversation or the existing action agent."""

        if not isinstance(message, str) or not message.strip():
            return self._response(
                "error",
                "none",
                "Please enter a message.",
            )

        message = message.strip()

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
                answer = self.ai.answer(
                    message,
                    recent_history=recent_history,
                )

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

            result = self.agent.execute(plan)

            return self._normalize_action_result(result)

        except Exception as exc:
            return self._response(
                "error",
                "orchestrator",
                "JARVIS could not complete the request safely.",
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
