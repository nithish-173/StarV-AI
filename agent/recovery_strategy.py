from dataclasses import dataclass, field
from typing import Any, Dict, List

from agent.root_cause_analyzer import RootCauseAnalyzer


@dataclass
class RecoveryStrategy:
    name: str
    actions: List[str]
    requires_user_approval: bool
    safe_to_automate: bool
    reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class RecoveryStrategyEngine:
    """
    Maps an analyzed root cause to a conservative recovery strategy.

    This engine only proposes a strategy. Actual execution remains under
    the existing Agent, PermissionManager, SecurityManager, and approval
    controls.
    """

    def get_strategy(self, root_cause):
        category = root_cause.category

        if category == RootCauseAnalyzer.SECURITY:
            return RecoveryStrategy(
                name="SECURITY_STOP",
                actions=["stop", "report_security_block"],
                requires_user_approval=True,
                safe_to_automate=False,
                reason="Security controls must not be bypassed.",
            )

        if category == RootCauseAnalyzer.PERMISSION:
            return RecoveryStrategy(
                name="PERMISSION_STOP",
                actions=["stop", "request_user_permission"],
                requires_user_approval=True,
                safe_to_automate=False,
                reason="Permission-controlled actions require user authorization.",
            )

        if category == RootCauseAnalyzer.MISSING_FILE:
            return RecoveryStrategy(
                name="MISSING_FILE_RECOVERY",
                actions=["locate_file", "verify_location", "retry"],
                requires_user_approval=False,
                safe_to_automate=True,
                reason="A missing file may be recoverable through safe location checks.",
            )

        if category == RootCauseAnalyzer.INVALID_PATH:
            return RecoveryStrategy(
                name="PATH_RECOVERY",
                actions=["validate_path", "use_verified_path", "retry"],
                requires_user_approval=False,
                safe_to_automate=True,
                reason="Only a verified path should be used for retry.",
            )

        if category == RootCauseAnalyzer.DEPENDENCY:
            return RecoveryStrategy(
                name="DEPENDENCY_RECOVERY",
                actions=[
                    "identify_dependency",
                    "check_installation",
                    "request_install_permission_if_needed",
                    "retry",
                ],
                requires_user_approval=True,
                safe_to_automate=False,
                reason="Installing software can change the environment and may require approval.",
            )

        if category == RootCauseAnalyzer.CODE_ERROR:
            return RecoveryStrategy(
                name="CODE_ERROR_RECOVERY",
                actions=[
                    "capture_error",
                    "identify_affected_file",
                    "prepare_repair",
                    "verify_repair",
                    "retry",
                ],
                requires_user_approval=True,
                safe_to_automate=False,
                reason="Code changes should be reviewed before modifying user files.",
            )

        if category == RootCauseAnalyzer.TOOL_FAILURE:
            return RecoveryStrategy(
                name="TOOL_FAILURE_RECOVERY",
                actions=["reinitialize_tool", "retry"],
                requires_user_approval=False,
                safe_to_automate=True,
                reason="A transient tool failure may be recoverable without changing user data.",
            )

        if category == RootCauseAnalyzer.VERIFICATION_FAILURE:
            return RecoveryStrategy(
                name="VERIFICATION_RECOVERY",
                actions=["recheck_result", "retry_if_safe"],
                requires_user_approval=False,
                safe_to_automate=True,
                reason="The result should be re-verified before considering the task successful.",
            )

        return RecoveryStrategy(
            name="UNKNOWN_STOP",
            actions=["stop", "report_unknown_failure"],
            requires_user_approval=True,
            safe_to_automate=False,
            reason="Unknown failures should not trigger blind automated actions.",
        )

    def plan(self, root_cause):
        return self.get_strategy(root_cause)
