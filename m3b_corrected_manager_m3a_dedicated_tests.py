import hashlib
import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()

MANAGER_HASH = "00C56E0EA7BF00B2E03D1A6B7477628412B64BCF600B1FDC31B210FD15FB720E"
CHECKPOINT_HASH = "C0F51928BE26B3455257D6BFBD6330E39B7C99968932B293D27DDA6A39BA8C7E"

def verify_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(f"Hash mismatch: {path}: {actual}")

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

manager_path = ROOT / "agent" / "manager.py"
checkpoint_path = ROOT / "agent" / "checkpoint_manager.py"

verify_hash(manager_path, MANAGER_HASH)
verify_hash(checkpoint_path, CHECKPOINT_HASH)

manager_module = load_module("m3a_manager_test", manager_path)
checkpoint_module = load_module("m3a_checkpoint_test", checkpoint_path)

Manager = manager_module.Manager
CheckpointManager = checkpoint_module.CheckpointManager

def assert_raises(callback, label):
    try:
        callback()
    except (ValueError, TypeError) as exc:
        print(f"[PASS] {label}: {type(exc).__name__}")
        return
    raise AssertionError(f"Expected validation failure: {label}")

def make_manifest(statuses):
    return {
        "steps": {
            step_id: {
                "action": action,
                "status": status,
                "resource": {},
                "pre_execution_evidence": {},
                "post_execution_evidence": None,
            }
            for step_id, action, status in statuses
        }
    }

derive = Manager._journal_step_states_from_history

print("========== M3-A DEDICATED TESTS ==========")

# TEST 1: Empty Journal means every step is PENDING.
manifest = make_manifest([
    ("step_1", "create_file", "PENDING"),
    ("step_2", "write_file", "PENDING"),
])

states = derive(manifest, [])

assert states == {
    "step_1": "PENDING",
    "step_2": "PENDING",
}
print("[PASS] Empty Journal initializes all steps as PENDING")

# TEST 2: Latest event per step is authoritative.
manifest = make_manifest([
    ("step_1", "create_file", "VERIFIED"),
    ("step_2", "write_file", "ACTION_COMPLETED"),
    ("step_3", "read_file", "PENDING"),
])

events = [
    {"step_id": "step_1", "action": "create_file", "status": "IN_PROGRESS"},
    {"step_id": "step_1", "action": "create_file", "status": "ACTION_COMPLETED"},
    {"step_id": "step_1", "action": "create_file", "status": "VERIFIED"},
    {"step_id": "step_2", "action": "write_file", "status": "IN_PROGRESS"},
    {"step_id": "step_2", "action": "write_file", "status": "ACTION_COMPLETED"},
]

states = derive(manifest, events)

assert states == {
    "step_1": "VERIFIED",
    "step_2": "ACTION_COMPLETED",
    "step_3": "PENDING",
}
print("[PASS] Latest Journal event determines each step state")

# TEST 3: Manifest and Journal state mismatch must fail closed.
bad_manifest = make_manifest([
    ("step_1", "create_file", "IN_PROGRESS"),
])

bad_events = [
    {"step_id": "step_1", "action": "create_file", "status": "VERIFIED"},
]

assert_raises(
    lambda: derive(bad_manifest, bad_events),
    "Manifest/Journal status mismatch rejected",
)

# TEST 4: Unknown step must fail closed.
assert_raises(
    lambda: derive(
        make_manifest([("step_1", "create_file", "PENDING")]),
        [{"step_id": "unknown", "action": "create_file", "status": "IN_PROGRESS"}],
    ),
    "Unknown Journal step rejected",
)

# TEST 5: Action mismatch must fail closed.
assert_raises(
    lambda: derive(
        make_manifest([("step_1", "create_file", "IN_PROGRESS")]),
        [{"step_id": "step_1", "action": "delete_file", "status": "IN_PROGRESS"}],
    ),
    "Journal action mismatch rejected",
)

# TEST 6: Invalid event must fail closed.
assert_raises(
    lambda: derive(
        make_manifest([("step_1", "create_file", "PENDING")]),
        ["not-an-event"],
    ),
    "Invalid Journal event rejected",
)

# TEST 7: New task initialization uses an isolated checkpoint directory.
with tempfile.TemporaryDirectory(prefix="personal_ai_m3a_") as temp_root:
    cm = CheckpointManager(
        checkpoint_dir=Path(temp_root) / "checkpoints"
    )

    manager = Manager(
        checkpoint_manager=cm,
        checkpoint_executor=lambda *args: [],
        verifier=lambda plan, execution: True,
    )

    plan = [
        {"step": "step_1", "action": "create_file", "path": "test.txt"},
        {"step": "step_2", "action": "write_file", "path": "test.txt"},
    ]

    context = manager._start_checkpoint(
        "m3a_isolated_initialization",
        "M3-A initialization test",
        plan,
        1001,
        "m3a_test_agent",
    )

    assert context["journal_step_states"] == {
        "step_1": "PENDING",
        "step_2": "PENDING",
    }

    assert context["journal_events"] == []
    print("[PASS] New checkpoint initializes Journal state in isolation")

print("========================================")
print("M3-A TEST RESULT: 7/7 PASS")
print("Agent execution: NOT INVOKED")
print("Production checkpoint directory: NOT USED")
print("Temporary directories: AUTO CLEANUP")
print("Training: NOT STARTED")
