from dataclasses import dataclass, field
from typing import Any, Dict

from agent.root_cause_analyzer import RootCauseAnalyzer
from agent.recovery_strategy import RecoveryStrategyEngine


@dataclass
class RecoveryDecision:
    action: str
    reason: str
    updated_plan: Any = None
    root_cause: Any = None
    strategy: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class RecoveryEngine:
    """
    Root-cause-aware recovery engine with explicit strategy selection.

    Flow:
        Failure
          -> RootCauseAnalyzer
          -> RecoveryStrategyEngine
          -> RecoveryDecision
    """

    RETRY = "RETRY"
    UPDATE_PLAN = "UPDATE_PLAN"
    WAIT_FOR_APPROVAL = "WAIT_FOR_APPROVAL"
    STOP = "STOP"

    def __init__(self):
        self.root_cause_analyzer = RootCauseAnalyzer()
        self.strategy_engine = RecoveryStrategyEngine()

    def diagnose(self, execution_result, verification_result):
        return self.root_cause_analyzer.analyze(
            execution_result,
            verification_result,
        )

    def diagnose_all(self, execution_result, verification_result):
        return self.root_cause_analyzer.analyze_all(
            execution_result,
            verification_result,
        )

    def get_strategy(self, root_cause):
        return self.strategy_engine.get_strategy(root_cause)

    def recover(self, plan, execution_result, verification_result):
        root_cause = self.diagnose(
            execution_result,
            verification_result,
        )

        strategy = self.get_strategy(root_cause)

        if root_cause.category in (
            RootCauseAnalyzer.SECURITY,
            RootCauseAnalyzer.PERMISSION,
        ):
            return RecoveryDecision(
                action=self.STOP,
                reason=strategy.reason,
                updated_plan=plan,
                root_cause=root_cause,
                strategy=strategy,
            )

        if strategy.requires_user_approval:
            return RecoveryDecision(
                action=self.WAIT_FOR_APPROVAL,
                reason=strategy.reason,
                updated_plan=plan,
                root_cause=root_cause,
                strategy=strategy,
            )

        if strategy.name == "UNKNOWN_STOP":
            return RecoveryDecision(
                action=self.STOP,
                reason=strategy.reason,
                updated_plan=plan,
                root_cause=root_cause,
                strategy=strategy,
            )

        if strategy.safe_to_automate:
            return RecoveryDecision(
                action=self.STOP,
                reason=(
                    "A recovery strategy was identified, but this project "
                    "does not have an execution component for the proposed "
                    "recovery actions. Automatic retry is disabled to avoid "
                    "repeating side effects without completing remediation."
                ),
                updated_plan=plan,
                root_cause=root_cause,
                strategy=strategy,
                metadata={
                    "proposed_strategy": strategy.name,
                    "proposed_actions": list(strategy.actions),
                    "recovery_actions_executed": False,
                    "automatic_retry_authorized": False,
                },
            )

        return RecoveryDecision(
            action=self.STOP,
            reason="No safe automated recovery strategy is available.",
            updated_plan=plan,
            root_cause=root_cause,
            strategy=strategy,
        )
