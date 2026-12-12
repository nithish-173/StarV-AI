import hashlib
import tempfile
from pathlib import Path

from agent.manager import Manager
from agent.checkpoint_manager import CheckpointManager

ROOT = Path.cwd()

EXPECTED_MANAGER_HASH = (
    "195DC7E9555C6C62F95ACE22F8CD21A4F9DF4E4CAA70D4E6D39EF197317E021D"
)
EXPECTED_CHECKPOINT_HASH = (
    "9F10F840601312C931354B6EA9E260CABFEEAEDBB0ADBF8A71E0772B8787AFCD"
)

OWNER_ID = 1001
AGENT_ID = "m2_isolated_test_agent"
REQUEST = "M2 isolated journal integration test"

PLAN = [{
    "step": "step_1",
    "action": "create_file",
    "path": "isolated_test.txt",
    "content": "M2 test content",
}]


def verify_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(
            f"Source hash mismatch: {path}: {actual}"
        )


def create_harness(temp_root, executor=None):
    cm = CheckpointManager(
        checkpoint_dir=Path(temp_root) / "checkpoints"
    )

    manager = Manager(
        checkpoint_manager=cm,
        checkpoint_executor=(
            executor if executor is not None
            else lambda *args, **kwargs: []
        ),
        verifier=lambda plan, execution: True,
        max_attempts=3,
    )

    return manager, cm


def seed_checkpoint(manager, task_id):
    return manager._start_checkpoint(
        task_id,
        REQUEST,
        PLAN,
        OWNER_ID,
        AGENT_ID,
    )


def expect_rejection(callback, label):
    try:
        callback()
    except Exception as exc:
        print(
            f"[PASS] {label}: "
            f"{type(exc).__name__}"
        )
        return

    raise AssertionError(
        f"Expected fail-closed rejection: {label}"
    )


# ---------------------------------------------------------
# TEST 1: Valid existing checkpoint resume
# ---------------------------------------------------------

def test_01_valid_resume():
    with tempfile.TemporaryDirectory(prefix="m3c_resume_01_") as tmp:
        manager, cm = create_harness(tmp)

        seed_checkpoint(manager, "m3c_resume_01")

        context = manager._start_checkpoint(
            "m3c_resume_01",
            REQUEST,
            PLAN,
            OWNER_ID,
            AGENT_ID,
            require_existing_checkpoint=True,
        )

        assert context["task_id"] == "m3c_resume_01"
        assert context["manifest_revision"] == 1
        assert context["journal_events"] == []
        assert context["journal_step_states"] == {
            "step_1": "PENDING"
        }

        resume = context["resume_state"]

        assert resume["plan"] == PLAN
        assert resume["results"] == []
        assert resume["journal_step_states"] == {
            "step_1": "PENDING"
        }
        assert resume["journal_events"] == []

        print("[PASS] Valid resume restores authoritative PENDING state")


# ---------------------------------------------------------
# TEST 2: Request mismatch
# ---------------------------------------------------------

def test_02_request_mismatch():
    with tempfile.TemporaryDirectory(prefix="m3c_resume_02_") as tmp:
        manager, cm = create_harness(tmp)

        seed_checkpoint(manager, "m3c_resume_02")

        expect_rejection(
            lambda: manager._start_checkpoint(
                "m3c_resume_02",
                REQUEST + " changed",
                PLAN,
                OWNER_ID,
                AGENT_ID,
                require_existing_checkpoint=True,
            ),
            "Request mismatch rejected",
        )


# ---------------------------------------------------------
# TEST 3: Exact plan mismatch
# ---------------------------------------------------------

def test_03_plan_mismatch():
    with tempfile.TemporaryDirectory(prefix="m3c_resume_03_") as tmp:
        manager, cm = create_harness(tmp)

        seed_checkpoint(manager, "m3c_resume_03")

        changed_plan = [{
            **PLAN[0],
            "content": "Changed content",
        }]

        expect_rejection(
            lambda: manager._start_checkpoint(
                "m3c_resume_03",
                REQUEST,
                changed_plan,
                OWNER_ID,
                AGENT_ID,
                require_existing_checkpoint=True,
            ),
            "Plan mismatch rejected",
        )


# ---------------------------------------------------------
# TEST 4: Missing Manifest
# ---------------------------------------------------------

def test_04_missing_manifest():
    with tempfile.TemporaryDirectory(prefix="m3c_resume_04_") as tmp:
        manager, cm = create_harness(tmp)

        seed_checkpoint(manager, "m3c_resume_04")

        manifest_path = cm._manifest_path(
            "m3c_resume_04",
            OWNER_ID,
            AGENT_ID,
        )

        assert manifest_path.is_file()
        manifest_path.unlink()

        expect_rejection(
            lambda: manager._start_checkpoint(
                "m3c_resume_04",
                REQUEST,
                PLAN,
                OWNER_ID,
                AGENT_ID,
                require_existing_checkpoint=True,
            ),
            "Missing Manifest rejected",
        )


# ---------------------------------------------------------
# TEST 5: Corrupt Journal
# ---------------------------------------------------------

def test_05_corrupt_journal():
    with tempfile.TemporaryDirectory(prefix="m3c_resume_05_") as tmp:
        manager, cm = create_harness(tmp)

        seed_checkpoint(manager, "m3c_resume_05")

        journal_path = cm._journal_path(
            "m3c_resume_05",
            OWNER_ID,
            AGENT_ID,
        )

        journal_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        journal_path.write_text(
            '{"corrupt": invalid json}\n',
            encoding="utf-8",
        )

        expect_rejection(
            lambda: manager._start_checkpoint(
                "m3c_resume_05",
                REQUEST,
                PLAN,
                OWNER_ID,
                AGENT_ID,
                require_existing_checkpoint=True,
            ),
            "Corrupt Journal rejected",
        )


# ---------------------------------------------------------
# TEST 6: Missing checkpoint with explicit resume
# ---------------------------------------------------------

def test_06_missing_checkpoint():
    with tempfile.TemporaryDirectory(prefix="m3c_resume_06_") as tmp:
        manager, cm = create_harness(tmp)

        expect_rejection(
            lambda: manager._start_checkpoint(
                "m3c_resume_06",
                REQUEST,
                PLAN,
                OWNER_ID,
                AGENT_ID,
                require_existing_checkpoint=True,
            ),
            "Missing checkpoint rejected",
        )


def main():
    verify_hash(
        ROOT / "agent" / "manager.py",
        EXPECTED_MANAGER_HASH,
    )
    verify_hash(
        ROOT / "agent" / "checkpoint_manager.py",
        EXPECTED_CHECKPOINT_HASH,
    )

    print("Manager SHA256: VERIFIED")
    print("Checkpoint SHA256: VERIFIED")

    tests = [
        test_01_valid_resume,
        test_02_request_mismatch,
        test_03_plan_mismatch,
        test_04_missing_manifest,
        test_05_corrupt_journal,
        test_06_missing_checkpoint,
    ]

    passed = 0

    print("\n========== M3-C MANAGER RESUME BATCH 2 ==========\n")

    for test in tests:
        test()
        passed += 1

    print("\n================================================")
    print(f"M3-C RESUME TESTS: {passed}/{len(tests)} PASS")
    print("Checkpoint storage: TemporaryDirectory")
    print("Agent execution: NOT INVOKED")
    print("Production source files modified: NONE")
    print("Production checkpoint: NOT USED")
    print("Model training: NOT RUN")


if __name__ == "__main__":
    main()
