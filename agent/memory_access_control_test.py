import tempfile
from pathlib import Path

from agent.memory_integration import MemoryIntegration


def main():
    with tempfile.TemporaryDirectory(prefix="personal_ai_acl_test_") as temp_dir:
        memory = MemoryIntegration(memory_dir=Path(temp_dir))

        stored = memory.store_fact(
            "Python is used for application development",
            owner_id=101,
            agent_id="main_chat",
            task_id="acl_test_1",
        )

        owner_allowed = memory.recall(
            "semantic",
            "Python application",
            owner_id=101,
            agent_id="main_chat",
        )

        other_owner_denied = memory.recall(
            "semantic",
            "Python application",
            owner_id=202,
            agent_id="main_chat",
        )

        other_agent_denied = memory.recall(
            "semantic",
            "Python application",
            owner_id=101,
            agent_id="coding_agent",
        )

        missing_identity_denied = memory.recall(
            "semantic",
            "Python application",
        )

        legacy = memory.memory.add(
            "semantic",
            "Legacy memory must remain restricted",
            {"source": "learning"},
        )

        legacy_denied = memory.recall(
            "semantic",
            "Legacy memory",
            owner_id=101,
            agent_id="main_chat",
        )

        training_disabled = (
            stored["metadata"]["permissions"]["model_training"] is False
        )

        checks = {
            "Owner access allowed": len(owner_allowed) == 1,
            "Other owner denied": len(other_owner_denied) == 0,
            "Other agent denied": len(other_agent_denied) == 0,
            "Missing identity denied": len(missing_identity_denied) == 0,
            "Legacy memory denied": len(legacy_denied) == 0,
            "Model training disabled": training_disabled,
        }

        for name, passed in checks.items():
            print(f"{name}: {'PASS' if passed else 'FAIL'}")

        if all(checks.values()):
            print("\nMemory Access Control Test: PASS")
        else:
            raise SystemExit("\nMemory Access Control Test: FAIL")


if __name__ == "__main__":
    main()
