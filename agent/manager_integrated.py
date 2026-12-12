from agent.manager import Manager
from agent.agent import StarVAgent
from permissions.permission_manager import PermissionManager


class AgentManager:
    """
    Safe integration between Manager and StarVAgent.
    Unknown execution outcomes are never treated as verified.
    """

    def __init__(self, ai=None, permissions=None, max_attempts=3):
        self.permissions = permissions or PermissionManager()
        self.agent = StarVAgent(ai, self.permissions)

        self.manager = Manager(
            planner=self._plan,
            executor=self._execute,
            verifier=self._verify,
            recovery=self._recover,
            max_attempts=max_attempts,
        )

    def _plan(self, request):
        if hasattr(self.agent, "plan") and callable(self.agent.plan):
            return self.agent.plan(request)

        parser = getattr(self.agent, "command_parser", None)

        if parser is not None:
            parse = getattr(parser, "parse", None)
            if callable(parse):
                return parse(request)

        return request

    def _execute(self, plan):
        return self.agent.execute(plan)

    def _verify(self, plan, execution_result):
        if execution_result is None:
            return {
                "verified": False,
                "status": "UNCONFIRMED",
                "reason": "No execution result.",
            }

        if isinstance(execution_result, dict):
            status = str(
                execution_result.get("status", "")
            ).strip().lower()

            if (
                execution_result.get("allowed") is False
                or status in {"error", "failed", "blocked"}
            ):
                return {
                    "verified": False,
                    "status": "FAILED",
                    "reason": "Execution failed or was blocked.",
                    "details": execution_result,
                }

            if status in {
                "unconfirmed",
                "unknown",
                "pending",
                "waiting_for_approval",
            }:
                return {
                    "verified": False,
                    "status": "UNCONFIRMED",
                    "reason": "Execution is not confirmed.",
                    "details": execution_result,
                }

            if execution_result.get("verified") is True:
                return {
                    "verified": True,
                    "status": "VERIFIED",
                    "details": execution_result,
                }

            if execution_result.get("verified") is False:
                return {
                    "verified": False,
                    "status": "FAILED",
                    "reason": "Verification explicitly failed.",
                    "details": execution_result,
                }

            return {
                "verified": False,
                "status": "UNCONFIRMED",
                "reason": "Success status alone is not verification evidence.",
                "details": execution_result,
            }

        if isinstance(execution_result, list):
            if not execution_result:
                return {
                    "verified": False,
                    "status": "UNCONFIRMED",
                    "reason": "Execution returned an empty result list.",
                }

            failures = []
            unconfirmed = []
            skipped = []

            for index, item in enumerate(execution_result):
                if not isinstance(item, dict):
                    unconfirmed.append({
                        "index": index,
                        "reason": "Invalid result format.",
                    })
                    continue

                verification_status = str(
                    item.get("verification_status", "")
                ).strip().upper()

                status = str(
                    item.get("status", "")
                ).strip().lower()

                if verification_status == "SKIPPED" or status == "skipped":
                    skipped.append(item)
                    continue

                if verification_status == "UNCONFIRMED":
                    unconfirmed.append(item)
                    continue

                if verification_status == "FAILED":
                    failures.append(item)
                    continue

                if (
                    item.get("allowed") is False
                    or status in {"error", "failed", "blocked"}
                ):
                    failures.append(item)
                    continue

                if status in {
                    "unconfirmed",
                    "unknown",
                    "pending",
                    "waiting_for_approval",
                }:
                    unconfirmed.append(item)
                    continue

                if (
                    verification_status == "VERIFIED"
                    or item.get("verified") is True
                ):
                    continue

                # A false or missing verification flag without explicit
                # failure evidence is unconfirmed, not automatically failed.
                unconfirmed.append(item)

            if failures:
                return {
                    "verified": False,
                    "status": "FAILED",
                    "failures": failures,
                    "unconfirmed": unconfirmed,
                    "skipped": skipped,
                }

            if unconfirmed:
                return {
                    "verified": False,
                    "status": "UNCONFIRMED",
                    "reason": "Some actions could not be verified.",
                    "unconfirmed": unconfirmed,
                    "skipped": skipped,
                }

            if skipped:
                return {
                    "verified": False,
                    "status": "UNCONFIRMED",
                    "reason": "Some dependent actions were skipped.",
                    "skipped": skipped,
                }

            return {
                "verified": True,
                "status": "VERIFIED",
                "reason": "Every executed action has verification evidence.",
            }

        return {
            "verified": False,
            "status": "UNCONFIRMED",
            "reason": "Unsupported execution result format.",
            "details": execution_result,
        }

    def _recover(self, plan, execution_result, verification_result):
        # Never replay an existing plan automatically.
        # A future recovery strategy must explicitly authorize safe retry.
        return {
            "updated_plan": plan,
            "retry": False,
            "recovery": "retry_not_authorized",
            "reason": verification_result,
        }

    def run(self, request):
        return self.manager.run(request)


def create_agent_manager(ai=None, permissions=None, max_attempts=3):
    return AgentManager(
        ai=ai,
        permissions=permissions,
        max_attempts=max_attempts,
    )
