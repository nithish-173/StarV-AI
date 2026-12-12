import tempfile
from pathlib import Path

from agent.memory_integration import MemoryIntegration


def main():
    with tempfile.TemporaryDirectory(prefix="personal_ai_memory_test_") as temp_dir:
        memory = MemoryIntegration(memory_dir=Path(temp_dir))

        owner_id = 101
        agent_id = "main_chat"
        task_id = "memory_integration_test"

        task = memory.start_task(
            "Create a Python application called TestApp",
            owner_id=owner_id,
            agent_id=agent_id,
            task_id=task_id,
        )

        episode = memory.record_episode(
            "Create a Python application called TestApp",
            {"status": "successful"},
            owner_id=owner_id,
            agent_id=agent_id,
            task_id=task_id,
        )

        procedure = memory.record_procedure(
            "Analyze request -> plan -> build -> test -> verify",
            owner_id=owner_id,
            agent_id=agent_id,
            task_id=task_id,
        )

        fact = memory.store_fact(
            "Python is used for application development",
            owner_id=owner_id,
            agent_id=agent_id,
            task_id=task_id,
        )

        preference = memory.store_preference(
            "User prefers step-by-step development",
            owner_id=owner_id,
            agent_id=agent_id,
            task_id=task_id,
        )

        recall_args = {
            "owner_id": owner_id,
            "agent_id": agent_id,
        }

        working_results = memory.recall(
            "working", "Python application", **recall_args
        )
        episodic_results = memory.recall(
            "episodic", "Python application", **recall_args
        )
        procedural_results = memory.recall(
            "procedural", "Analyze request plan build", **recall_args
        )
        semantic_results = memory.recall(
            "semantic", "Python application", **recall_args
        )
        preference_results = memory.recall(
            "preferences", "step-by-step development", **recall_args
        )

        print("Working memory stored:", bool(task))
        print("Episodic memory stored:", bool(episode))
        print("Procedural memory stored:", bool(procedure))
        print("Semantic memory stored:", bool(fact))
        print("Preferences stored:", bool(preference))

        print("Working recall:", len(working_results))
        print("Episodic recall:", len(episodic_results))
        print("Procedural recall:", len(procedural_results))
        print("Semantic recall:", len(semantic_results))
        print("Preferences recall:", len(preference_results))

        print("Memory summary:", memory.summary(owner_id=owner_id, agent_id=agent_id))

        checks = [
            bool(task),
            bool(episode),
            bool(procedure),
            bool(fact),
            bool(preference),
            len(working_results) == 1,
            len(episodic_results) == 1,
            len(procedural_results) == 1,
            len(semantic_results) == 1,
            len(preference_results) == 1,
        ]

        if all(checks):
            print("\\nIsolated Memory Integration Test: PASS")
        else:
            raise SystemExit("\\nIsolated Memory Integration Test: FAIL")


if __name__ == "__main__":
    main()

