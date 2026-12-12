import hashlib
import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()

EXPECTED_MANAGER_HASH = (
    "3D3434196576B9207F28F18F2BCB205B923080AFD49A569187F528775DA13835"
)
EXPECTED_CHECKPOINT_HASH = (
    "C0F51928BE26B3455257D6BFBD6330E39B7C99968932B293D27DDA6A39BA8C7E"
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


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def assert_raises(callback, label):
    try:
        callback()
    except Exception as exc:
        print(f"[PASS] {label}: {type(exc).__name__}")
        return exc
    raise AssertionError(f"Expected exception: {label}")


manager_path = ROOT / "agent" / "manager.py"
checkpoint_path = ROOT / "agent" / "checkpoint_manager.py"

verify_hash(manager_path, EXPECTED_MANAGER_HASH)
verify_hash(checkpoint_path, EXPECTED_CHECKPOINT_HASH)

manager_module = load_module("m2_manager_module", manager_path)
checkpoint_module = load_module(
    "m2_checkpoint_module", checkpoint_path
)

Manager = manager_module.Manager
CheckpointManager = checkpoint_module.CheckpointManager


def create_harness(temp_root, executor):
    cm = CheckpointManager(
        checkpoint_dir=Path(temp_root) / "checkpoints"
    )

    manager = Manager(
        checkpoint_manager=cm,
        checkpoint_executor=executor,
        verifier=lambda plan, execution: True,
        max_attempts=3,
    )

    return manager, cm


def run_task(manager, task_id):
    return manager.run(
        REQUEST,
        prepared_plan=PLAN,
        task_id=task_id,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
    )


# ---------------------------------------------------------
# TEST 1: Complete three-event lifecycle
# ---------------------------------------------------------

def test_01_complete_event_lifecycle():
    def executor(
        plan, resume_state, checkpoint_callback,
        execution_context, journal_callback
    ):
        journal_callback(
            "step_1", "create_file", "IN_PROGRESS"
        )
        journal_callback(
            "step_1",
            "create_file",
            "ACTION_COMPLETED",
            {"executor_status": "SUCCESS"},
        )
        journal_callback(
            "step_1",
            "create_file",
            "VERIFIED",
            {"verified": True},
        )
        return []

    with tempfile.TemporaryDirectory(prefix="m2_test_01_") as tmp:
        manager, cm = create_harness(tmp, executor)

        result = run_task(manager, "m2_case_01")

        manifest = cm.load_task_manifest(
            "m2_case_01",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )
        events = cm.load_action_journal(
            "m2_case_01",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        assert result.status == "SUCCESS", result.error
        assert manifest["revision"] == 4
        assert manifest["steps"]["step_1"]["status"] == "VERIFIED"
        assert len(events) == 3
        assert [e["status"] for e in events] == [
            "IN_PROGRESS",
            "ACTION_COMPLETED",
            "VERIFIED",
        ]

        step = manifest["steps"]["step_1"]
        assert len(
            step["pre_execution_evidence"]["journal_events"]
        ) == 1
        assert len(
            step["post_execution_evidence"]["journal_events"]
        ) == 2

        for event in events:
            assert event["manifest_revision"] >= 2
            assert len(event["manifest_sha256"]) == 64

        print("[PASS] Complete event lifecycle and evidence persistence")


# ---------------------------------------------------------
# TEST 2: Manifest save failure blocks Journal append
# ---------------------------------------------------------

def test_02_manifest_failure_blocks_journal():
    state = {"append_calls": 0}

    def executor(
        plan, resume_state, checkpoint_callback,
        execution_context, journal_callback
    ):
        cm.save_task_manifest = lambda *a, **k: (
            (_ for _ in ()).throw(OSError("simulated manifest failure"))
        )

        original_append = cm.append_action_event

        def tracked_append(*args, **kwargs):
            state["append_calls"] += 1
            return original_append(*args, **kwargs)

        cm.append_action_event = tracked_append

        journal_callback(
            "step_1", "create_file", "IN_PROGRESS"
        )
        return []

    with tempfile.TemporaryDirectory(prefix="m2_test_02_") as tmp:
        manager, cm = create_harness(tmp, executor)

        result = run_task(manager, "m2_case_02")

        assert result.status == "ERROR"
        assert result.checkpoint_status == "ERROR"
        assert state["append_calls"] == 0

        events = cm.load_action_journal(
            "m2_case_02",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )
        assert events == []

        print("[PASS] Manifest failure prevents Journal append")


# ---------------------------------------------------------
# TEST 3: Journal failure leaves task fail-closed
# ---------------------------------------------------------

def test_03_journal_failure_fails_closed():
    state = {"executor_calls": 0}

    def executor(
        plan, resume_state, checkpoint_callback,
        execution_context, journal_callback
    ):
        state["executor_calls"] += 1

        def fail_append(*args, **kwargs):
            raise OSError("simulated journal append failure")

        cm.append_action_event = fail_append

        journal_callback(
            "step_1", "create_file", "IN_PROGRESS"
        )
        return []

    with tempfile.TemporaryDirectory(prefix="m2_test_03_") as tmp:
        manager, cm = create_harness(tmp, executor)

        result = run_task(manager, "m2_case_03")

        assert result.status == "ERROR"
        assert result.checkpoint_status == "ERROR"
        assert state["executor_calls"] == 1

        manifest = cm.load_task_manifest(
            "m2_case_03",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )
        assert manifest["revision"] == 2
        assert manifest["steps"]["step_1"]["status"] == "IN_PROGRESS"

        assert_raises(
            lambda: manager._start_checkpoint(
                "m2_case_03",
                REQUEST,
                PLAN,
                OWNER_ID,
                AGENT_ID,
                require_existing_checkpoint=True,
            ),
            "Resume rejected after Manifest/Journal mismatch",
        )

        print("[PASS] Journal failure stops execution and blocks resume")


# ---------------------------------------------------------
# TEST 4: Wrong action rejected before Manifest update
# ---------------------------------------------------------

def test_04_wrong_action_rejected():
    def executor(
        plan, resume_state, checkpoint_callback,
        execution_context, journal_callback
    ):
        journal_callback(
            "step_1", "delete_file", "IN_PROGRESS"
        )
        return []

    with tempfile.TemporaryDirectory(prefix="m2_test_04_") as tmp:
        manager, cm = create_harness(tmp, executor)

        result = run_task(manager, "m2_case_04")

        manifest = cm.load_task_manifest(
            "m2_case_04",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )
        events = cm.load_action_journal(
            "m2_case_04",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        assert result.status == "ERROR"
        assert manifest["revision"] == 1
        assert manifest["steps"]["step_1"]["status"] == "PENDING"
        assert events == []

        print("[PASS] Wrong action rejected without persistence")


# ---------------------------------------------------------
# TEST 5: Invalid status rejected before Manifest update
# ---------------------------------------------------------

def test_05_invalid_status_rejected():
    def executor(
        plan, resume_state, checkpoint_callback,
        execution_context, journal_callback
    ):
        journal_callback(
            "step_1", "create_file", "INVALID_STATUS"
        )
        return []

    with tempfile.TemporaryDirectory(prefix="m2_test_05_") as tmp:
        manager, cm = create_harness(tmp, executor)

        result = run_task(manager, "m2_case_05")

        manifest = cm.load_task_manifest(
            "m2_case_05",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        assert result.status == "ERROR"
        assert manifest["revision"] == 1
        assert manifest["steps"]["step_1"]["status"] == "PENDING"

        print("[PASS] Invalid status rejected before Manifest update")


if __name__ == "__main__":
    tests = [
        test_01_complete_event_lifecycle,
        test_02_manifest_failure_blocks_journal,
        test_03_journal_failure_fails_closed,
        test_04_wrong_action_rejected,
        test_05_invalid_status_rejected,
    ]

    passed = 0

    print("\n========== M2 ISOLATED TESTS ==========\n")

    for test in tests:
        test()
        passed += 1

    print("\n=======================================")
    print(f"M2 TEST RESULT: {passed}/{len(tests)} PASS")
    print("Agent execution: NOT INVOKED")
    print("Temporary directories: AUTO CLEANUP")
    print("Training: NOT STARTED")
    print("Production checkpoint directory: NOT USED")

