import hashlib
import importlib.util
import json
import tempfile
from datetime import datetime, timezone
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


def load_manager_class():
    actual = hashlib.sha256(SOURCE.read_bytes()).hexdigest()

    if actual.lower() != EXPECTED_SOURCE_HASH.lower():
        raise RuntimeError(
            f"Source hash mismatch: {actual}"
        )

    spec = importlib.util.spec_from_file_location(
        "phase2_batch2_manager",
        SOURCE,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.CheckpointManager


CheckpointManager = load_manager_class()


def make_steps(status="PENDING"):
    return {
        "step_001": {
            "action": "test_action",
            "resource": {},
            "status": status,
            "pre_execution_evidence": {},
            "post_execution_evidence": None,
        }
    }


def create_manager(temp_dir):
    return CheckpointManager(checkpoint_dir=temp_dir)


def save_manifest(manager, task_id, status, expected_revision):
    return manager.save_task_manifest(
        task_id,
        PLAN_FINGERPRINT,
        make_steps(status),
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
        expected_revision=expected_revision,
    )


def append_event(manager, task_id, manifest, status):
    return manager.append_action_event(
        task_id=task_id,
        step_id="step_001",
        action="test_action",
        status=status,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
        manifest_revision=manifest["revision"],
        manifest_sha256=manager._manifest_fingerprint(manifest),
        details={},
    )


def expect_value_error(operation, expected_text=None):
    try:
        operation()
    except ValueError as exc:
        if expected_text and expected_text not in str(exc):
            raise AssertionError(
                f"Unexpected rejection reason: {exc}"
            ) from exc
        return

    raise AssertionError("Invalid data was accepted.")


# TEST 1: Manifest status mismatch.
def test_status_mismatch(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_b2_status"

    save_manifest(manager, task_id, "PENDING", 0)
    manifest = save_manifest(manager, task_id, "PENDING", 1)

    expect_value_error(
        lambda: append_event(
            manager, task_id, manifest, "IN_PROGRESS"
        ),
        "Journal status does not match",
    )


# TEST 2: Missing manifest.
def test_missing_manifest(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_b2_missing"

    expect_value_error(
        lambda: manager.append_action_event(
            task_id=task_id,
            step_id="step_001",
            action="test_action",
            status="PENDING",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            manifest_revision=2,
            manifest_sha256="a" * 64,
            details={},
        ),
        "Manifest is missing",
    )


# TEST 3: Corrupted immutable manifest snapshot.
def test_corrupt_snapshot(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_b2_corrupt"

    save_manifest(manager, task_id, "PENDING", 0)
    manifest = save_manifest(manager, task_id, "PENDING", 1)

    snapshot_path = manager._manifest_revision_path(
        task_id,
        OWNER_ID,
        AGENT_ID,
        manifest["revision"],
    )

    if not snapshot_path.is_file():
        raise AssertionError("Immutable snapshot does not exist.")

    correct_hash = manager._manifest_fingerprint(manifest)

    snapshot_path.write_bytes(b'{"corrupt":true}\n')

    expect_value_error(
        lambda: manager.append_action_event(
            task_id=task_id,
            step_id="step_001",
            action="test_action",
            status="PENDING",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            manifest_revision=2,
            manifest_sha256=correct_hash,
            details={},
        )
    )


# TEST 4: Orphaned manifest revision.
def test_orphaned_revision(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_b2_orphan"

    save_manifest(manager, task_id, "PENDING", 0)
    save_manifest(manager, task_id, "PENDING", 1)

    expect_value_error(
        lambda: manager.load_action_journal(
            task_id,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        ),
        "Manifest has an unjournaled revision",
    )


# TEST 5: Legacy Journal V1 unbound record.
def test_legacy_journal_rejected(temp_dir):
    manager = create_manager(temp_dir)
    task_id = "phase2_b2_legacy"

    save_manifest(manager, task_id, "PENDING", 0)

    journal_path = manager._journal_path(
        task_id,
        OWNER_ID,
        AGENT_ID,
    )
    journal_path.parent.mkdir(parents=True, exist_ok=True)

    legacy_event = {
        "schema_version": 1,
        "sequence": 1,
        "task_id": task_id,
        "owner_id": OWNER_ID,
        "agent_id": AGENT_ID,
        "step_id": "step_001",
        "action": "test_action",
        "status": "PENDING",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "details": {},
    }

    journal_path.write_text(
        json.dumps(legacy_event, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    expect_value_error(
        lambda: manager.load_action_journal(
            task_id,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        ),
        "Unsupported journal schema version",
    )


def run_test(name, function):
    try:
        with tempfile.TemporaryDirectory(
            prefix="PersonalAI_Phase2_Batch2_"
        ) as temp_dir:
            function(Path(temp_dir))

        print(f"[PASS] {name}")
        return True

    except Exception as exc:
        print(f"[FAIL] {name}")
        print(f"       {type(exc).__name__}: {exc}")
        return False


def main():
    print("=" * 65)
    print("PHASE 2 - JOURNAL/MANIFEST BINDING V1")
    print("ISOLATED TEST BATCH 2")
    print("=" * 65)

    tests = [
        ("Manifest status mismatch rejection", test_status_mismatch),
        ("Missing manifest rejection", test_missing_manifest),
        ("Corrupted immutable snapshot rejection", test_corrupt_snapshot),
        ("Orphaned manifest revision detection", test_orphaned_revision),
        ("Legacy Journal V1 fail-closed rejection", test_legacy_journal_rejected),
    ]

    passed = 0
    failed = 0

    for name, function in tests:
        if run_test(name, function):
            passed += 1
        else:
            failed += 1

    print("=" * 65)
    print(f"PASSED: {passed}")
    print(f"FAILED: {failed}")
    print("PRODUCTION CHECKPOINTS: NOT TOUCHED")
    print("V7.5 CHECKPOINT: NOT TOUCHED")
    print("ORIGINAL DATASETS: NOT TOUCHED")
    print("MODEL TRAINING: NOT STARTED")
    print("=" * 65)

    if failed:
        raise SystemExit(1)

    print("RESULT: ALL BATCH 2 TESTS PASSED")


if __name__ == "__main__":
    main()
