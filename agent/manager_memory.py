
from agent.manager_with_checkpoint import CheckpointedManager
from agent.memory_integration import MemoryIntegration


class MemoryAwareManager(CheckpointedManager):
    """Checkpointed manager with owner/agent-scoped task memory."""

    def __init__(
        self,
        planner,
        executor,
        verifier,
        recovery,
        checkpoint_manager=None,
        memory_integration=None,
    ):
        super().__init__(
            planner=planner,
            executor=executor,
            verifier=verifier,
            recovery=recovery,
            checkpoint_manager=checkpoint_manager,
        )

        # Dependency injection allows isolated memory storage in tests.
        self.memory_integration = (
            memory_integration
            if memory_integration is not None
            else MemoryIntegration()
        )

    def _resolve_task_id(self, task_id):
        if (
            not isinstance(task_id, str)
            or not self.checkpoint_manager.TASK_ID_PATTERN.fullmatch(task_id)
        ):
            raise ValueError(
                "A valid orchestrator-generated task_id is required."
            )

        return task_id

    def run(
        self,
        request,
        task_id=None,
        *,
        owner_id=None,
        agent_id=None,
    ):
        # Strict identity validation BEFORE any memory write
        # or checkpoint creation.
        self.checkpoint_manager._require_identity(
            owner_id,
            agent_id,
        )

        resolved_task_id = self._resolve_task_id(task_id)

        # Store current task in owner/agent-scoped working memory.
        self.memory_integration.start_task(
            request,
            owner_id=owner_id,
            agent_id=agent_id,
            task_id=resolved_task_id,
        )

        try:
            result = super().run(
                request=request,
                task_id=resolved_task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )
        except Exception as execution_exc:
            # Preserve the original execution exception if lifecycle closure
            # also fails. The secondary failure is attached as an exception note.
            try:
                self.memory_integration.finish_task(
                    request,
                    "error",
                    owner_id=owner_id,
                    agent_id=agent_id,
                    task_id=resolved_task_id,
                )
            except Exception as memory_exc:
                if hasattr(execution_exc, "add_note"):
                    execution_exc.add_note(
                        f"Secondary finish_task failure: {memory_exc}"
                    )
            raise

        status = (
            result.get("status", "unknown")
            if isinstance(result, dict)
            else getattr(result, "status", "unknown")
        )

        # Close the working-memory lifecycle for every returned status.
        memory_errors = []
        try:
            self.memory_integration.finish_task(
                request,
                status,
                owner_id=owner_id,
                agent_id=agent_id,
                task_id=resolved_task_id,
            )
        except Exception as exc:
            memory_errors.append(f"finish_task: {exc}")

        # Store execution history in owner/agent-scoped episodic memory.
        try:
            self.memory_integration.record_episode(
                request,
                result,
                owner_id=owner_id,
                agent_id=agent_id,
                task_id=resolved_task_id,
            )
        except Exception as exc:
            memory_errors.append(f"record_episode: {exc}")

        # Store successful workflow pattern only after verified success.
        if self._is_successful(result):
            try:
                self.memory_integration.record_procedure(
                    {
                        "request": request,
                        "workflow": "planning → execution → verification",
                    },
                    owner_id=owner_id,
                    agent_id=agent_id,
                    task_id=resolved_task_id,
                )
            except Exception as exc:
                memory_errors.append(f"record_procedure: {exc}")

        if memory_errors and isinstance(result, dict):
            result.setdefault("memory_errors", []).extend(memory_errors)

        return result

    def _is_successful(self, result):
        if isinstance(result, dict):
            return result.get("status") == "SUCCESS"

        return getattr(result, "status", None) == "SUCCESS"

    def memory_summary(self, *, owner_id=None, agent_id=None):
        self.checkpoint_manager._require_identity(
            owner_id,
            agent_id,
        )

        return self.memory_integration.summary(
            owner_id=owner_id,
            agent_id=agent_id,
        )
