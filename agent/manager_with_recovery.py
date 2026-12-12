from agent.manager import Manager


class RecoveryManager(Manager):
    """
    Backward-compatible wrapper.
    Automatic RecoveryEngine execution and retry are disabled.
    """

    def __init__(
        self,
        planner=None,
        executor=None,
        verifier=None,
        max_attempts=3,
    ):
        super().__init__(
            planner=planner,
            executor=executor,
            verifier=verifier,
            recovery=None,
            max_attempts=1,
            resume_executor=None,
        )

    def _recover(self, plan, execution_result, verification_result):
        """Compatibility method; recovery is never authorized."""
        return {
            "updated_plan": plan,
            "retry": False,
            "stop": True,
            "reason": "Automatic recovery is disabled by global fail-stop policy.",
        }


def create_recovery_manager(
    planner=None,
    executor=None,
    verifier=None,
    max_attempts=3,
):
    return RecoveryManager(
        planner=planner,
        executor=executor,
        verifier=verifier,
        max_attempts=1,
    )
