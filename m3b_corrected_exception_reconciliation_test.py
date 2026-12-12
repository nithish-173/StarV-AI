import hashlib
import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()

EXPECTED_MANAGER_HASH = (
    "00C56E0EA7BF00B2E03D1A6B7477628412B64BCF600B1FDC31B210FD15FB720E"
)
EXPECTED_CHECKPOINT_HASH = (
    "C0F51928BE26B3455257D6BFBD6330E39B7C99968932B293D27DDA6A39BA8C7E"
)

OWNER_ID = 1001
AGENT_ID = "m3b_exception_test_agent"
TASK_ID = "m3b_exception_case"
REQUEST = "M3-B executor exception reconciliation test"

PLAN = [{
    "step": "step_1",
    "action": "create_file",
    "path": "isolated_exception_test.txt",
    "content": "Fake executor only",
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


manager_path = ROOT / "agent" / "manager.py"
checkpoint_path = ROOT / "agent" / "checkpoint_manager.py"

verify_hash(manager_path, EXPECTED_MANAGER_HASH)
verify_hash(checkpoint_path, EXPECTED_CHECKPOINT_HASH)

manager_module = load_module("m3b_exception_manager", manager_path)
checkpoint_module = load_module(
    "m3b_exception_checkpoint", checkpoint_path
)

Manager = manager_module.Manager
CheckpointManager = checkpoint_module.CheckpointManager

state = {
    "executor_calls": 0,
    "recovery_calls": 0,
    "verifier_calls": 0,
}


def fake_executor(
    plan,
    resume_state,
    checkpoint_callback,
    execution_context,
    journal_callback,
):
    state["executor_calls"] += 1

    assert isinstance(resume_state, dict)
    assert resume_state["journal_step_states"]["step_1"] == "PENDING"

    # Persist IN_PROGRESS successfully before simulating a crash.
    journal_callback(
        "step_1",
        "create_file",
        "IN_PROGRESS",
        {"test_marker": "before_fake_exception"},
    )

    raise RuntimeError("SIMULATED_EXECUTOR_EXCEPTION")


def fake_recovery(*args, **kwargs):
    state["recovery_calls"] += 1
    return {"unexpected": "recovery_called"}


def fake_verifier(*args, **kwargs):
    state["verifier_calls"] += 1
    return True


def main():
    with tempfile.TemporaryDirectory(
        prefix="m3b_exception_reconciliation_"
    ) as tmp:

        cm = CheckpointManager(
            checkpoint_dir=Path(tmp) / "checkpoints"
        )

        manager = Manager(
            checkpoint_manager=cm,
            checkpoint_executor=fake_executor,
            verifier=fake_verifier,
            recovery=fake_recovery,
            max_attempts=3,
        )

        result = manager.run(
            REQUEST,
            prepared_plan=PLAN,
            task_id=TASK_ID,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        manifest = cm.load_task_manifest(
            TASK_ID,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        events = cm.load_action_journal(
            TASK_ID,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        assert state["executor_calls"] == 1, state
        assert state["recovery_calls"] == 0, state
        assert state["verifier_calls"] == 0, state

        assert result.status == "NEEDS_RECONCILIATION", result.status
        assert manifest["steps"]["step_1"]["status"] == "NEEDS_RECONCILIATION"
        assert [event["status"] for event in events] == [
            "IN_PROGRESS",
            "NEEDS_RECONCILIATION",
        ]
        assert result.error == "SIMULATED_EXECUTOR_EXCEPTION", result.error

        print("[PASS] Fake executor invoked exactly once")
        print("[PASS] IN_PROGRESS event persisted before exception")
        print("[PASS] Recovery was not invoked")
        print("[PASS] Generic verifier was not invoked")
        print("[PASS] Manifest reconciled to NEEDS_RECONCILIATION")
        print("[PASS] Journal records IN_PROGRESS then NEEDS_RECONCILIATION")
        print(f"[OBSERVED] Manager final status: {result.status}")
        print(f"[OBSERVED] Checkpoint status: {result.checkpoint_status}")
        print("[PASS] Temporary checkpoint directory isolated")

    print("\nM3-B EXCEPTION TEST: PASS")
    print("Real Agent execution: NOT INVOKED")
    print("Production checkpoint directory: NOT USED")
    print("Training: NOT STARTED")


if __name__ == "__main__":
    main()
