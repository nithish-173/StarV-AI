import hashlib
import tempfile
from pathlib import Path

from agent.checkpoint_manager import CheckpointManager
from agent.manager import Manager


EXPECTED_MANAGER = (
    "195DC7E9555C6C62F95ACE22F8CD21A4F9DF4E4CAA70D4E6D39EF197317E021D"
)
EXPECTED_CHECKPOINT = (
    "9F10F840601312C931354B6EA9E260CABFEEAEDBB0ADBF8A71E0772B8787AFCD"
)

OWNER_ID = 1001
AGENT_ID = "m2_isolated_test_agent"
REQUEST = "M2 isolated journal integration test"

PLAN = [
    {
        "step": "step_1",
        "action": "create_file",
        "path": "isolated_test.txt",
        "content": "M2 test content",
    }
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_source_hashes():
    manager_hash = sha256("agent/manager.py").upper()
    checkpoint_hash = sha256("agent/checkpoint_manager.py").upper()

    if manager_hash != EXPECTED_MANAGER:
        raise RuntimeError(
            f"Manager hash mismatch: {manager_hash}"
        )

    if checkpoint_hash != EXPECTED_CHECKPOINT:
        raise RuntimeError(
            f"Checkpoint hash mismatch: {checkpoint_hash}"
        )

    print("Manager SHA256: VERIFIED")
    print("Checkpoint SHA256: VERIFIED")


def create_harness(temp_root, calls):
    cm = CheckpointManager(
        checkpoint_dir=Path(temp_root) / "checkpoints"
    )

    def fake_executor(*args, **kwargs):
        calls["executor"] += 1
        return []

    manager = Manager(
        checkpoint_manager=cm,
        checkpoint_executor=fake_executor,
        verifier=lambda plan, execution: True,
        recovery=lambda *args, **kwargs: None,
        max_attempts=3,
    )

    return manager, cm


def seed_checkpoint(manager, task_id):
    context = manager._start_checkpoint(
        task_id,
        REQUEST,
        PLAN,
        OWNER_ID,
        AGENT_ID,
    )

    if not isinstance(context, dict):
        raise AssertionError("Checkpoint seed failed")

    if context.get("manifest_revision") != 1:
        raise AssertionError("Unexpected initial Manifest revision")

    if context.get("journal_step_states") != {"step_1": "PENDING"}:
        raise AssertionError("Unexpected initial Journal state")


def run_resume(manager, task_id, request=REQUEST, plan=PLAN):
    return manager.run(
        request,
        prepared_plan=plan,
        task_id=task_id,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
        require_existing_checkpoint=True,
    )


def assert_rejected(result, calls, label):
    if result.status != "ERROR":
        raise AssertionError(
            f"{label}: expected ERROR, got {result.status}"
        )

    if calls["executor"] != 0:
        raise AssertionError(
            f"{label}: executor invoked {calls['executor']} time(s)"
        )

    print(f"PASS: {label}")


def test_request_mismatch():
    with tempfile.TemporaryDirectory() as root:
        calls = {"executor": 0}
        manager, _ = create_harness(root, calls)

        task_id = "m3c_run_request_mismatch"
        seed_checkpoint(manager, task_id)

        result = run_resume(
            manager,
            task_id,
            request=REQUEST + " changed",
        )

        assert_rejected(
            result,
            calls,
            "Request mismatch rejected before execution",
        )


def test_plan_mismatch():
    with tempfile.TemporaryDirectory() as root:
        calls = {"executor": 0}
        manager, _ = create_harness(root, calls)

        task_id = "m3c_run_plan_mismatch"
        seed_checkpoint(manager, task_id)

        changed_plan = [
            {
                **PLAN[0],
                "content": "Changed content",
            }
        ]

        result = run_resume(
            manager,
            task_id,
            plan=changed_plan,
        )

        assert_rejected(
            result,
            calls,
            "Plan mismatch rejected before execution",
        )


def test_missing_manifest():
    with tempfile.TemporaryDirectory() as root:
        calls = {"executor": 0}
        manager, cm = create_harness(root, calls)

        task_id = "m3c_run_missing_manifest"
        seed_checkpoint(manager, task_id)

        manifest_path = cm._manifest_path(
            task_id,
            OWNER_ID,
            AGENT_ID,
        )
        Path(manifest_path).unlink()

        result = run_resume(manager, task_id)

        assert_rejected(
            result,
            calls,
            "Missing Manifest rejected before execution",
        )


def test_corrupt_journal():
    with tempfile.TemporaryDirectory() as root:
        calls = {"executor": 0}
        manager, cm = create_harness(root, calls)

        task_id = "m3c_run_corrupt_journal"
        seed_checkpoint(manager, task_id)

        journal_path = cm._journal_path(
            task_id,
            OWNER_ID,
            AGENT_ID,
        )

        Path(journal_path).write_text(
            '{"corrupt": invalid json}\n',
            encoding="utf-8",
        )

        result = run_resume(manager, task_id)

        assert_rejected(
            result,
            calls,
            "Corrupt Journal rejected before execution",
        )


def test_missing_checkpoint():
    with tempfile.TemporaryDirectory() as root:
        calls = {"executor": 0}
        manager, _ = create_harness(root, calls)

        task_id = "m3c_run_missing_checkpoint"

        result = run_resume(manager, task_id)

        assert_rejected(
            result,
            calls,
            "Missing checkpoint rejected before execution",
        )


def main():
    print("========== M3-C MANAGER RESUME RUN BATCH 3 ==========")

    verify_source_hashes()

    tests = [
        test_request_mismatch,
        test_plan_mismatch,
        test_missing_manifest,
        test_corrupt_journal,
        test_missing_checkpoint,
    ]

    passed = 0

    for test in tests:
        test()
        passed += 1

    print("-----------------------------------------------")
    print(f"M3-C MANAGER RESUME RUN TESTS: {passed}/{len(tests)} PASS")
    print("Checkpoint storage: TemporaryDirectory")
    print("Executor: Fake only")
    print("Agent execution: NOT INVOKED")
    print("Production source files modified: NONE")
    print("Production checkpoint: NOT USED")
    print("Model training: NOT RUN")


if __name__ == "__main__":
    main()

