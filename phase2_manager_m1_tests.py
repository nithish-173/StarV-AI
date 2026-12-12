import hashlib
import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()

EXPECTED_MANAGER_HASH = (
    "72AAEB2D0F7D5139D7F01DEE2C8469EACB2D35F450E8F836D130ED6BDBA806DE"
)

EXPECTED_CHECKPOINT_HASH = (
    "C0F51928BE26B3455257D6BFBD6330E39B7C99968932B293D27DDA6A39BA8C7E"
)

OWNER_ID = 1001
AGENT_ID = "m1_isolated_test_agent"
REQUEST = "Create an isolated test file"

PLAN = [
    {
        "step": "step_1",
        "action": "create_file",
        "path": "isolated_test.txt",
        "content": "M1 test content",
    }
]


def verify_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(
            f"Source hash mismatch: {path.name}: {actual}"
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

manager_module = load_module("m1_manager_module", manager_path)
checkpoint_module = load_module(
    "m1_checkpoint_module", checkpoint_path
)

Manager = manager_module.Manager
CheckpointManager = checkpoint_module.CheckpointManager


def create_harness(temp_root, task_id):
    checkpoint_dir = temp_root / "checkpoints"

    cm = CheckpointManager(checkpoint_dir=checkpoint_dir)

    manager = Manager(
        checkpoint_manager=cm,
        checkpoint_executor=lambda *args, **kwargs: None,
    )

    return manager, cm


def start_new_task(manager, task_id):
    return manager._start_checkpoint(
        task_id,
        REQUEST,
        PLAN,
        OWNER_ID,
        AGENT_ID,
    )


def test_01_new_manifest_initialization():
    with tempfile.TemporaryDirectory(prefix="m1_test_01_") as tmp:
        manager, cm = create_harness(Path(tmp), "m1_case_01")

        context = start_new_task(manager, "m1_case_01")

        manifest = cm.load_task_manifest(
            "m1_case_01",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        assert context["manifest_revision"] == 1
        assert manifest["revision"] == 1
        assert manifest["steps"]["step_1"]["status"] == "PENDING"
        assert context["journal_events"] == []

        print("[PASS] New task Manifest revision 1 initialization")


def test_02_plan_manifest_mapping():
    mapped = Manager._manifest_steps_from_plan(PLAN)

    assert list(mapped.keys()) == ["step_1"]
    assert mapped["step_1"]["action"] == "create_file"
    assert mapped["step_1"]["resource"] == {
        "path": "isolated_test.txt",
        "content": "M1 test content",
    }
    assert mapped["step_1"]["status"] == "PENDING"

    print("[PASS] Exact plan-to-Manifest mapping")


def test_03_valid_resume():
    with tempfile.TemporaryDirectory(prefix="m1_test_03_") as tmp:
        manager, cm = create_harness(Path(tmp), "m1_case_03")

        start_new_task(manager, "m1_case_03")

        context = manager._start_checkpoint(
            "m1_case_03",
            REQUEST,
            PLAN,
            OWNER_ID,
            AGENT_ID,
            require_existing_checkpoint=True,
        )

        assert context["manifest_revision"] == 1
        assert context["resume_state"] is not None
        assert context["journal_events"] == []

        print("[PASS] Valid existing task resume")


def test_04_missing_manifest():
    with tempfile.TemporaryDirectory(prefix="m1_test_04_") as tmp:
        manager, cm = create_harness(Path(tmp), "m1_case_04")

        start_new_task(manager, "m1_case_04")

        manifest_path = cm._manifest_path(
            "m1_case_04", OWNER_ID, AGENT_ID
        )
        manifest_path.unlink()

        assert_raises(
            lambda: manager._start_checkpoint(
                "m1_case_04",
                REQUEST,
                PLAN,
                OWNER_ID,
                AGENT_ID,
                require_existing_checkpoint=True,
            ),
            "Missing Manifest fail-closed",
        )


def test_05_corrupted_manifest():
    with tempfile.TemporaryDirectory(prefix="m1_test_05_") as tmp:
        manager, cm = create_harness(Path(tmp), "m1_case_05")

        start_new_task(manager, "m1_case_05")

        manifest_path = cm._manifest_path(
            "m1_case_05", OWNER_ID, AGENT_ID
        )
        manifest_path.write_text("{ invalid json", encoding="utf-8")

        assert_raises(
            lambda: manager._start_checkpoint(
                "m1_case_05",
                REQUEST,
                PLAN,
                OWNER_ID,
                AGENT_ID,
                require_existing_checkpoint=True,
            ),
            "Corrupted Manifest fail-closed",
        )


def test_06_wrong_plan_fingerprint():
    with tempfile.TemporaryDirectory(prefix="m1_test_06_") as tmp:
        manager, cm = create_harness(Path(tmp), "m1_case_06")

        start_new_task(manager, "m1_case_06")

        manifest = cm.load_task_manifest(
            "m1_case_06",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        cm.save_task_manifest(
            "m1_case_06",
            "0" * 64,
            manifest["steps"],
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=1,
        )

        assert_raises(
            lambda: manager._start_checkpoint(
                "m1_case_06",
                REQUEST,
                PLAN,
                OWNER_ID,
                AGENT_ID,
                require_existing_checkpoint=True,
            ),
            "Wrong plan fingerprint rejection",
        )


def test_07_manifest_journal_revision_mismatch():
    with tempfile.TemporaryDirectory(prefix="m1_test_07_") as tmp:
        manager, cm = create_harness(Path(tmp), "m1_case_07")

        start_new_task(manager, "m1_case_07")

        manifest = cm.load_task_manifest(
            "m1_case_07",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        cm.save_task_manifest(
            "m1_case_07",
            manifest["plan_fingerprint"],
            manifest["steps"],
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=1,
        )

        assert_raises(
            lambda: manager._start_checkpoint(
                "m1_case_07",
                REQUEST,
                PLAN,
                OWNER_ID,
                AGENT_ID,
                require_existing_checkpoint=True,
            ),
            "Manifest/Journal revision mismatch rejection",
        )


def test_08_manifest_persistence_failure():
    with tempfile.TemporaryDirectory(prefix="m1_test_08_") as tmp:
        manager, cm = create_harness(Path(tmp), "m1_case_08")

        def fail_manifest_save(*args, **kwargs):
            raise OSError("Simulated Manifest persistence failure")

        cm.save_task_manifest = fail_manifest_save

        assert_raises(
            lambda: manager._start_checkpoint(
                "m1_case_08",
                REQUEST,
                PLAN,
                OWNER_ID,
                AGENT_ID,
            ),
            "Manifest persistence failure blocks context",
        )

        assert cm.exists(
            "m1_case_08",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        manifest = cm.load_task_manifest(
            "m1_case_08",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        assert manifest is None

        print("[PASS] No executable context after persistence failure")


tests = [
    test_01_new_manifest_initialization,
    test_02_plan_manifest_mapping,
    test_03_valid_resume,
    test_04_missing_manifest,
    test_05_corrupted_manifest,
    test_06_wrong_plan_fingerprint,
    test_07_manifest_journal_revision_mismatch,
    test_08_manifest_persistence_failure,
]

print("=" * 65)
print("MANAGER INTEGRATION V1 - M1 ISOLATED TESTS")
print("=" * 65)

passed = 0
failed = 0

for test in tests:
    try:
        test()
        passed += 1
    except Exception as exc:
        failed += 1
        print(f"[FAIL] {test.__name__}: {type(exc).__name__}: {exc}")

print("=" * 65)
print(f"PASSED: {passed}")
print(f"FAILED: {failed}")
print("PRODUCTION CHECKPOINTS: NOT TOUCHED")
print("V7.5 CHECKPOINT: NOT TOUCHED")
print("ORIGINAL DATASETS: NOT TOUCHED")
print("MODEL TRAINING: NOT STARTED")

if failed:
    print("RESULT: INVESTIGATION REQUIRED")
    sys.exit(1)

print("RESULT: ALL M1 ISOLATED TESTS PASSED")
