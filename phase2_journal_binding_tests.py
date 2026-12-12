import hashlib
import importlib.util
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "agent" / "checkpoint_manager.py"

EXPECTED_SOURCE_HASH = (
    "c0f51928be26b3455257d6bfbd6330e39"
    "b7c99968932b293d27dda6a39ba8c7e"
)

OWNER_ID = 900001
AGENT_ID = "phase2-isolated-test"
PLAN_FINGERPRINT = "a" * 64


def load_checkpoint_manager():
    actual = hashlib.sha256(SOURCE.read_bytes()).hexdigest()

    if actual.lower() != EXPECTED_SOURCE_HASH.lower():
        raise RuntimeError(
            f"Source hash mismatch: {actual}"
        )

    spec = importlib.util.spec_from_file_location(
        "phase2_checkpoint_manager_test", SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.CheckpointManager


CheckpointManager = load_checkpoint_manager()


def make_steps(status="PENDING", action="test_action"):
    return {
        "step_001": {
            "action": action,
            "resource": {},
            "status": status,
            "pre_execution_evidence": {},
            "post_execution_evidence": None,
        }
    }


def create_manager(temp_dir):
    return CheckpointManager(checkpoint_dir=temp_dir)


def create_manifest(manager, task_id, steps, expected_revision):
    return manager.save_task_manifest(
        task_id,
        PLAN_FINGERPRINT,
        steps,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
        expected_revision=expected_revision,
    )


def append_event(
    manager, task_id, revision, status,
    action="test_action", supplied_hash=None
):
    manifest = manager.load_task_manifest(
        task_id,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
    )

    manifest_hash = manager._manifest_fingerprint(manifest)

    return manager.append_action_event(
        task_id=task_id,
        step_id="step_001",
        action=action,
        status=status,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
        manifest_revision=revision,
        manifest_sha256=(
            supplied_hash if supplied_hash is not None
            else manifest_hash
        ),
        details={},
    )


def test_manifest_create_load(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_test_001"

    created = create_manifest(
        manager, task_id, make_steps(), 0
    )

    loaded = manager.load_task_manifest(
        task_id,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
        expected_revision=1,
    )

    assert created["revision"] == 1
    assert loaded["revision"] == 1
    assert loaded["steps"]["step_001"]["status"] == "PENDING"


def test_valid_journal_append(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_test_002"

    create_manifest(manager, task_id, make_steps(), 0)
    create_manifest(
        manager, task_id, make_steps("PENDING"), 1
    )

    event = append_event(
        manager, task_id, 2, "PENDING"
    )

    assert event["schema_version"] == 2
    assert event["manifest_revision"] == 2

    events = manager.load_action_journal(
        task_id,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
    )
    assert len(events) == 1


def test_wrong_manifest_hash_rejected(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_test_003"

    create_manifest(manager, task_id, make_steps(), 0)
    create_manifest(
        manager, task_id, make_steps("PENDING"), 1
    )

    try:
        append_event(
            manager, task_id, 2, "PENDING",
            supplied_hash="0" * 64,
        )
    except ValueError:
        return

    raise AssertionError("Incorrect manifest hash was accepted.")


def test_wrong_revision_rejected(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_test_004"

    create_manifest(manager, task_id, make_steps(), 0)
    create_manifest(
        manager, task_id, make_steps("PENDING"), 1
    )

    try:
        append_event(manager, task_id, 3, "PENDING")
    except ValueError:
        return

    raise AssertionError("Incorrect revision was accepted.")


def test_action_mismatch_rejected(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_test_005"

    create_manifest(
        manager, task_id,
        make_steps(action="expected_action"), 0
    )
    create_manifest(
        manager, task_id,
        make_steps("PENDING", action="expected_action"), 1
    )

    try:
        append_event(
            manager, task_id, 2, "PENDING",
            action="different_action",
        )
    except ValueError:
        return

    raise AssertionError("Action mismatch was accepted.")


def test_historical_revision_binding(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_test_006"

    create_manifest(manager, task_id, make_steps(), 0)

    create_manifest(
        manager, task_id, make_steps("PENDING"), 1
    )
    append_event(manager, task_id, 2, "PENDING")

    create_manifest(
        manager, task_id, make_steps("IN_PROGRESS"), 2
    )
    append_event(manager, task_id, 3, "IN_PROGRESS")

    events = manager.load_action_journal(
        task_id,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
    )

    assert len(events) == 2
    assert events[0]["manifest_revision"] == 2
    assert events[1]["manifest_revision"] == 3
    assert (
        events[0]["manifest_sha256"]
        != events[1]["manifest_sha256"]
    )


def run_test(name, test_function):
    try:
        with tempfile.TemporaryDirectory(
            prefix="PersonalAI_Phase2_"
        ) as temp_dir:
            test_function(Path(temp_dir))

        print(f"[PASS] {name}")
        return True

    except Exception as exc:
        print(f"[FAIL] {name}")
        print(f"       {type(exc).__name__}: {exc}")
        return False


def main():
    print("=" * 60)
    print("PHASE 2 - JOURNAL/MANIFEST BINDING V1")
    print("ISOLATED TEST BATCH 1")
    print("=" * 60)

    tests = [
        ("Manifest create and load", test_manifest_create_load),
        ("Valid Journal V2 append", test_valid_journal_append),
        ("Wrong SHA-256 rejection", test_wrong_manifest_hash_rejected),
        ("Wrong revision rejection", test_wrong_revision_rejected),
        ("Action mismatch rejection", test_action_mismatch_rejected),
        ("Historical revision binding", test_historical_revision_binding),
    ]

    passed = 0
    failed = 0

    for name, test in tests:
        if run_test(name, test):
            passed += 1
        else:
            failed += 1

    print("=" * 60)
    print(f"PASSED: {passed}")
    print(f"FAILED: {failed}")
    print("PRODUCTION CHECKPOINTS: NOT TOUCHED")
    print("V7.5 CHECKPOINT: NOT TOUCHED")
    print("ORIGINAL DATASETS: NOT TOUCHED")
    print("MODEL TRAINING: NOT STARTED")
    print("=" * 60)

    if failed:
        raise SystemExit(1)

    print("RESULT: ALL BATCH 1 TESTS PASSED")


if __name__ == "__main__":
    main()
