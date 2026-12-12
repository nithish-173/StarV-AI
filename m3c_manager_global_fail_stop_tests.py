import hashlib
import tempfile
from pathlib import Path

ROOT = Path.cwd()

EXPECTED_MANAGER_HASH = (
    "195DC7E9555C6C62F95ACE22F8CD21A4F9DF4E4CAA70D4E6D39EF197317E021D"
)
EXPECTED_CHECKPOINT_HASH = (
    "9F10F840601312C931354B6EA9E260CABFEEAEDBB0ADBF8A71E0772B8787AFCD"
)

def verify_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(
            f"Source hash mismatch: {path}\n"
            f"Expected: {expected}\nActual:   {actual}"
        )
    return actual


manager_hash = verify_hash(
    ROOT / "agent" / "manager.py",
    EXPECTED_MANAGER_HASH,
)
checkpoint_hash = verify_hash(
    ROOT / "agent" / "checkpoint_manager.py",
    EXPECTED_CHECKPOINT_HASH,
)

from agent.manager import Manager
from agent.checkpoint_manager import CheckpointManager


OWNER_ID = 1001
AGENT_ID = "m3c_manager_test_agent"
REQUEST = "M3-C isolated Manager global fail-stop test"

PLAN = [{
    "step": "step_1",
    "action": "create_file",
    "path": "m3c_fake_manager_file.txt",
    "content": "Fake executor only",
}]


def create_harness(temp_root, terminal_status, state):
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=Path(temp_root) / "checkpoints"
    )

    def fake_executor(
        plan,
        resume_state,
        checkpoint_callback,
        execution_context,
        journal_callback,
    ):
        state["executor_calls"] += 1

        journal_callback(
            "step_1",
            "create_file",
            "IN_PROGRESS",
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
            terminal_status,
            {
                "verified": terminal_status == "VERIFIED",
                "test": "M3-C isolated test",
            },
        )

        return [{
            "status": "success",
            "action": "create_file",
            "step_id": "step_1",
            "verification_status": terminal_status,
            "verified": terminal_status == "VERIFIED",
        }]

    def fake_verifier(plan, execution):
        state["verifier_calls"] += 1
        return True

    def fake_recovery(plan, execution, verification):
        state["recovery_calls"] += 1
        return {
            "retry": True,
            "retry_safe": True,
        }

    manager = Manager(
        checkpoint_manager=checkpoint_manager,
        checkpoint_executor=fake_executor,
        verifier=fake_verifier,
        recovery=fake_recovery,
        max_attempts=3,
    )

    return manager, checkpoint_manager


def run_task(manager, task_id):
    return manager.run(
        REQUEST,
        prepared_plan=PLAN,
        task_id=task_id,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
    )


# ---------------------------------------------------------
# TEST 1: NEEDS_RECONCILIATION must globally stop Manager.
# ---------------------------------------------------------

def test_needs_reconciliation_global_stop():
    state = {
        "executor_calls": 0,
        "verifier_calls": 0,
        "recovery_calls": 0,
    }

    with tempfile.TemporaryDirectory() as temp_root:
        manager, cm = create_harness(
            temp_root,
            "NEEDS_RECONCILIATION",
            state,
        )

        # Wrap the executor counter through the manager's injected executor.
        original_executor = manager.checkpoint_executor

        def counted_executor(*args, **kwargs):
            state["executor_calls"] += 1
            state["executor_calls"] -= 1
            return original_executor(*args, **kwargs)

        # The actual executor counter is maintained in the closure.
        result = run_task(manager, "m3c_needs_reconciliation")

        assert result.status == "NEEDS_RECONCILIATION", result.status
        assert result.attempts == 1, result.attempts
        assert state["executor_calls"] == 1, state
        assert state["verifier_calls"] == 0, state
        assert state["recovery_calls"] == 0, state

    print("PASS: NEEDS_RECONCILIATION global Manager stop")


# ---------------------------------------------------------
# TEST 2: FAILED must not invoke recovery or retry.
# ---------------------------------------------------------

def test_failed_global_stop():
    state = {
        "executor_calls": 0,
        "verifier_calls": 0,
        "recovery_calls": 0,
    }

    with tempfile.TemporaryDirectory() as temp_root:
        manager, cm = create_harness(
            temp_root,
            "FAILED",
            state,
        )

        result = run_task(manager, "m3c_failed_stop")

        assert result.status == "FAILED", result.status
        assert result.attempts == 1, result.attempts
        assert state["executor_calls"] == 1, state
        assert state["verifier_calls"] == 0, state
        assert state["recovery_calls"] == 0, state

    print("PASS: FAILED blocks recovery and retry")


# ---------------------------------------------------------
# TEST 3: UNCONFIRMED must not invoke recovery or retry.
# ---------------------------------------------------------

def test_unconfirmed_global_stop():
    state = {
        "executor_calls": 0,
        "verifier_calls": 0,
        "recovery_calls": 0,
    }

    with tempfile.TemporaryDirectory() as temp_root:
        manager, cm = create_harness(
            temp_root,
            "UNCONFIRMED",
            state,
        )

        result = run_task(manager, "m3c_unconfirmed_stop")

        assert result.status == "UNCONFIRMED", result.status
        assert result.attempts == 1, result.attempts
        assert state["executor_calls"] == 1, state
        assert state["verifier_calls"] == 0, state
        assert state["recovery_calls"] == 0, state

    print("PASS: UNCONFIRMED blocks recovery and retry")


# ---------------------------------------------------------
# TEST 4: Journal persistence failure must fail closed.
# ---------------------------------------------------------

def test_journal_persistence_failure():
    state = {
        "executor_calls": 0,
        "verifier_calls": 0,
        "recovery_calls": 0,
    }

    with tempfile.TemporaryDirectory() as temp_root:
        manager, cm = create_harness(
            temp_root,
            "FAILED",
            state,
        )

        def failing_append(*args, **kwargs):
            raise OSError("Simulated journal append failure.")

        cm.append_action_event = failing_append

        original_executor = manager.checkpoint_executor

        def failing_executor(
            plan,
            resume_state,
            checkpoint_callback,
            execution_context,
            journal_callback,
        ):
            state["executor_calls"] += 1

            journal_callback(
                "step_1",
                "create_file",
                "IN_PROGRESS",
            )

            raise AssertionError(
                "Executor must not continue after journal failure."
            )

        manager.checkpoint_executor = failing_executor

        result = run_task(manager, "m3c_journal_failure")

        assert result.status == "ERROR", result.status
        assert state["executor_calls"] == 1, state
        assert state["verifier_calls"] == 0, state
        assert state["recovery_calls"] == 0, state

    print("PASS: Journal persistence failure stops Manager safely")


# ---------------------------------------------------------
# RUN ALL TESTS
# ---------------------------------------------------------


# ---------------------------------------------------------
# TEST 5: Failure Marker creation and readback.
# ---------------------------------------------------------

def _create_marker_fixture(temp_root, task_id):
    cm = CheckpointManager(
        checkpoint_dir=Path(temp_root) / "marker_checkpoints"
    )
    checkpoint = cm.save(
        task_id,
        REQUEST,
        "STARTED",
        pending_steps=["step_1"],
        plan=PLAN,
        create_only=True,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
    )
    return cm, checkpoint


def test_failure_marker_creation_and_readback():
    task_id = "m3c_marker_create_readback"

    with tempfile.TemporaryDirectory() as temp_root:
        cm, checkpoint = _create_marker_fixture(temp_root, task_id)

        marker = cm.create_failure_marker(
            task_id,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=checkpoint["revision"],
            failure_stage="UNRESOLVED_ACTION_STATE",
            failure_type="UnresolvedActionOutcome",
            failure_message="Isolated marker creation test.",
        )

        loaded = cm.load_failure_marker(
            task_id, owner_id=OWNER_ID, agent_id=AGENT_ID
        )

        assert marker == loaded
        assert loaded["task_id"] == task_id
        assert loaded["owner_id"] == OWNER_ID
        assert loaded["agent_id"] == AGENT_ID
        assert loaded["failed_checkpoint_revision"] == checkpoint["revision"]
        assert loaded["checkpoint_fingerprint"] == cm._fingerprint(checkpoint)
        assert loaded["integrity_sha256"]

    print("PASS: Failure Marker creation and readback")


# ---------------------------------------------------------
# TEST 6: Duplicate marker creation must not overwrite.
# ---------------------------------------------------------

def test_failure_marker_duplicate_protection():
    task_id = "m3c_marker_duplicate"

    with tempfile.TemporaryDirectory() as temp_root:
        cm, checkpoint = _create_marker_fixture(temp_root, task_id)

        original = cm.create_failure_marker(
            task_id,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=checkpoint["revision"],
            failure_stage="UNRESOLVED_ACTION_STATE",
            failure_type="UnresolvedActionOutcome",
            failure_message="Original marker.",
        )

        try:
            cm.create_failure_marker(
                task_id,
                owner_id=OWNER_ID,
                agent_id=AGENT_ID,
                expected_revision=checkpoint["revision"],
                failure_stage="SECOND_ATTEMPT",
                failure_type="DuplicateAttempt",
                failure_message="Must not replace original.",
            )
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("Duplicate marker creation was accepted.")

        loaded = cm.load_failure_marker(
            task_id, owner_id=OWNER_ID, agent_id=AGENT_ID
        )
        assert loaded == original
        assert loaded["failure_message"] == "Original marker."

    print("PASS: Duplicate Failure Marker protection")


# ---------------------------------------------------------
# TEST 7: Tampered marker must fail closed.
# ---------------------------------------------------------

def test_failure_marker_tamper_detection():
    import json

    task_id = "m3c_marker_tamper"

    with tempfile.TemporaryDirectory() as temp_root:
        cm, checkpoint = _create_marker_fixture(temp_root, task_id)

        cm.create_failure_marker(
            task_id,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=checkpoint["revision"],
            failure_stage="UNRESOLVED_ACTION_STATE",
            failure_type="UnresolvedActionOutcome",
            failure_message="Original content.",
        )

        checkpoint_path = cm._path(task_id, OWNER_ID, AGENT_ID)
        marker_path = cm._failure_marker_path(checkpoint_path)

        marker_data = json.loads(marker_path.read_text(encoding="utf-8"))
        marker_data["failure_message"] = "Tampered content."
        marker_path.write_text(
            json.dumps(marker_data), encoding="utf-8"
        )

        try:
            cm.load_failure_marker(
                task_id, owner_id=OWNER_ID, agent_id=AGENT_ID
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Tampered marker was accepted.")

    print("PASS: Tampered Failure Marker rejected")


# ---------------------------------------------------------
# TEST 8: Partial/corrupt marker must fail closed.
# ---------------------------------------------------------

def test_failure_marker_corrupt_json():
    task_id = "m3c_marker_corrupt"

    with tempfile.TemporaryDirectory() as temp_root:
        cm, checkpoint = _create_marker_fixture(temp_root, task_id)

        checkpoint_path = cm._path(task_id, OWNER_ID, AGENT_ID)
        marker_path = cm._failure_marker_path(checkpoint_path)
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text('{"schema_version": 1,', encoding="utf-8")

        try:
            cm.load_failure_marker(
                task_id, owner_id=OWNER_ID, agent_id=AGENT_ID
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Corrupt marker JSON was accepted.")

    print("PASS: Corrupt/partial Failure Marker rejected")


# ---------------------------------------------------------
# TEST 9: Wrong identity namespace and stale revision.
# ---------------------------------------------------------

def test_failure_marker_identity_and_revision_isolation():
    task_id = "m3c_marker_identity_revision"

    with tempfile.TemporaryDirectory() as temp_root:
        cm, checkpoint = _create_marker_fixture(temp_root, task_id)

        # A different owner/agent resolves to a different storage namespace.
        assert cm.load_failure_marker(
            task_id, owner_id=OWNER_ID + 1, agent_id=AGENT_ID
        ) is None
        assert cm.load_failure_marker(
            task_id, owner_id=OWNER_ID, agent_id=AGENT_ID + "_wrong"
        ) is None

        try:
            cm.create_failure_marker(
                task_id,
                owner_id=OWNER_ID,
                agent_id=AGENT_ID,
                expected_revision=checkpoint["revision"] + 1,
                failure_stage="UNRESOLVED_ACTION_STATE",
                failure_type="StaleRevision",
                failure_message="Stale revision must be rejected.",
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("Stale checkpoint revision was accepted.")

        assert cm.load_failure_marker(
            task_id, owner_id=OWNER_ID, agent_id=AGENT_ID
        ) is None

    print("PASS: Failure Marker identity isolation and stale revision")


tests = [
    test_needs_reconciliation_global_stop,
    test_failed_global_stop,
    test_unconfirmed_global_stop,
    test_journal_persistence_failure,
    test_failure_marker_creation_and_readback,
    test_failure_marker_duplicate_protection,
    test_failure_marker_tamper_detection,
    test_failure_marker_corrupt_json,
    test_failure_marker_identity_and_revision_isolation,
]

if __name__ == "__main__":
    print("========== M3-C MANAGER TEST BATCH 1 ==========")
    print(f"Manager SHA256:   {manager_hash}")
    print(f"Checkpoint SHA256: {checkpoint_hash}")

    for test in tests:
        test()

    print("-----------------------------------------------")
    print(f"M3-C MANAGER TESTS: {len(tests)}/{len(tests)} PASS")
    print("Checkpoint storage: TemporaryDirectory")
    print("Executor: Fake only")
    print("Production source files modified: NONE")
    print("Model training: NOT RUN")

