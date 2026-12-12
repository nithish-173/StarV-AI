
import hashlib
import importlib.util
import json
import tempfile
import traceback
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "agent" / "checkpoint_manager.py"

OWNER_ID = 987654321
AGENT_ID = "phase1-isolated-test"

PLAN_FINGERPRINT = hashlib.sha256(
    b"phase1-isolated-test-plan"
).hexdigest()


def load_checkpoint_manager():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    spec = importlib.util.spec_from_file_location(
        "phase1_checkpoint_manager",
        SOURCE,
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.CheckpointManager


CheckpointManager = load_checkpoint_manager()


def new_steps(status="PENDING"):
    return {
        "1": {
            "action": "create_file",
            "resource": {
                "path": "isolated-test-file.txt"
            },
            "status": status,
            "pre_execution_evidence": {},
            "post_execution_evidence": None,
        }
    }


def create_manager(temp_dir):
    return CheckpointManager(checkpoint_dir=temp_dir)


def assert_true(condition, message):
    if not condition:
        raise AssertionError(message)


def test_create_and_load():
    with tempfile.TemporaryDirectory(
        prefix="PAI_Phase1_Create_"
    ) as temp_dir:

        manager = create_manager(temp_dir)

        manifest = manager.save_task_manifest(
            "phase1_create_test",
            PLAN_FINGERPRINT,
            new_steps(),
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=0,
        )

        assert_true(manifest["revision"] == 1, "Revision 1 missing.")
        assert_true(
            manifest["history_schema_version"] == 1,
            "History schema version missing.",
        )

        revision_path = manager._manifest_revision_path(
            "phase1_create_test",
            OWNER_ID,
            AGENT_ID,
            1,
        )

        assert_true(revision_path.is_file(), "Revision snapshot missing.")

        loaded = manager.load_task_manifest(
            "phase1_create_test",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        assert_true(loaded == manifest, "Loaded manifest differs.")

        expected_hash = manager._manifest_fingerprint(manifest)

        assert_true(
            manager.verify_task_manifest(
                "phase1_create_test",
                owner_id=OWNER_ID,
                agent_id=AGENT_ID,
                expected_revision=1,
                expected_sha256=expected_hash,
            ),
            "Manifest verification failed.",
        )


def test_revision_update():
    with tempfile.TemporaryDirectory(
        prefix="PAI_Phase1_Update_"
    ) as temp_dir:

        manager = create_manager(temp_dir)
        task_id = "phase1_update_test"

        first = manager.save_task_manifest(
            task_id,
            PLAN_FINGERPRINT,
            new_steps("PENDING"),
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=0,
        )

        rev1_path = manager._manifest_revision_path(
            task_id, OWNER_ID, AGENT_ID, 1
        )
        old_snapshot = rev1_path.read_bytes()

        second = manager.save_task_manifest(
            task_id,
            PLAN_FINGERPRINT,
            new_steps("IN_PROGRESS"),
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=1,
        )

        rev2_path = manager._manifest_revision_path(
            task_id, OWNER_ID, AGENT_ID, 2
        )

        assert_true(second["revision"] == 2, "Revision 2 missing.")
        assert_true(rev2_path.is_file(), "Revision 2 snapshot missing.")
        assert_true(
            rev1_path.read_bytes() == old_snapshot,
            "Previous revision was modified.",
        )

        latest = manager.load_task_manifest(
            task_id,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        assert_true(latest["revision"] == 2, "Latest revision incorrect.")
        assert_true(
            latest["steps"]["1"]["status"] == "IN_PROGRESS",
            "Updated step status incorrect.",
        )


def test_stale_revision_rejected():
    with tempfile.TemporaryDirectory(
        prefix="PAI_Phase1_CAS_"
    ) as temp_dir:

        manager = create_manager(temp_dir)
        task_id = "phase1_cas_test"

        manager.save_task_manifest(
            task_id,
            PLAN_FINGERPRINT,
            new_steps(),
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=0,
        )

        try:
            manager.save_task_manifest(
                task_id,
                PLAN_FINGERPRINT,
                new_steps("IN_PROGRESS"),
                owner_id=OWNER_ID,
                agent_id=AGENT_ID,
                expected_revision=0,
            )
        except RuntimeError:
            return

        raise AssertionError("Stale revision was not rejected.")


def test_missing_snapshot_rejected():
    with tempfile.TemporaryDirectory(
        prefix="PAI_Phase1_Missing_"
    ) as temp_dir:

        manager = create_manager(temp_dir)
        task_id = "phase1_missing_test"

        manager.save_task_manifest(
            task_id,
            PLAN_FINGERPRINT,
            new_steps(),
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=0,
        )

        snapshot = manager._manifest_revision_path(
            task_id, OWNER_ID, AGENT_ID, 1
        )

        snapshot.unlink()

        try:
            manager.load_task_manifest(
                task_id,
                owner_id=OWNER_ID,
                agent_id=AGENT_ID,
            )
        except (ValueError, OSError):
            return

        raise AssertionError("Missing historical snapshot was accepted.")


def test_corrupt_snapshot_rejected():
    with tempfile.TemporaryDirectory(
        prefix="PAI_Phase1_Corrupt_"
    ) as temp_dir:

        manager = create_manager(temp_dir)
        task_id = "phase1_corrupt_test"

        manager.save_task_manifest(
            task_id,
            PLAN_FINGERPRINT,
            new_steps(),
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=0,
        )

        snapshot = manager._manifest_revision_path(
            task_id, OWNER_ID, AGENT_ID, 1
        )

        snapshot.write_text(
            '{"corrupted": true}',
            encoding="utf-8",
        )

        try:
            manager.load_task_manifest(
                task_id,
                owner_id=OWNER_ID,
                agent_id=AGENT_ID,
            )
        except (ValueError, OSError):
            return

        raise AssertionError("Corrupted snapshot was accepted.")


def test_crash_gap_protection():
    with tempfile.TemporaryDirectory(
        prefix="PAI_Phase1_CrashGap_"
    ) as temp_dir:

        manager = create_manager(temp_dir)
        task_id = "phase1_crash_gap_test"

        first = manager.save_task_manifest(
            task_id,
            PLAN_FINGERPRINT,
            new_steps(),
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=0,
        )

        # Simulate a crash after revision 2 snapshot creation,
        # but before the latest manifest pointer is replaced.
        orphan = deepcopy(first)
        orphan["revision"] = 2
        orphan["updated_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        orphan_path = manager._manifest_revision_path(
            task_id, OWNER_ID, AGENT_ID, 2
        )

        manager._persist_manifest_json_unlocked(
            orphan_path,
            orphan,
            immutable=True,
        )

        try:
            manager.save_task_manifest(
                task_id,
                PLAN_FINGERPRINT,
                new_steps("IN_PROGRESS"),
                owner_id=OWNER_ID,
                agent_id=AGENT_ID,
                expected_revision=1,
            )
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Conflicting orphan revision was not rejected."
            )

        latest = manager.load_task_manifest(
            task_id,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
        )

        assert_true(
            latest["revision"] == 1,
            "Latest manifest changed during crash-gap test.",
        )


def test_temporary_storage_isolation():
    with tempfile.TemporaryDirectory(
        prefix="PAI_Phase1_Isolation_"
    ) as temp_dir:

        manager = create_manager(temp_dir)

        assert_true(
            Path(manager.checkpoint_dir).resolve()
            == Path(temp_dir).resolve(),
            "Manager is not using the temporary directory.",
        )


TESTS = [
    ("Create and load manifest", test_create_and_load),
    ("Immutable revision history", test_revision_update),
    ("Stale revision rejection", test_stale_revision_rejected),
    ("Missing snapshot rejection", test_missing_snapshot_rejected),
    ("Corrupt snapshot rejection", test_corrupt_snapshot_rejected),
    ("Crash-gap conflict protection", test_crash_gap_protection),
    ("Temporary storage isolation", test_temporary_storage_isolation),
]


def main():
    passed = 0
    failed = 0

    print("\nPHASE 1 MANIFEST ISOLATED TESTS")
    print("=" * 50)

    for name, test_function in TESTS:
        try:
            test_function()
            passed += 1
            print("[PASS]", name)

        except Exception:
            failed += 1
            print("[FAIL]", name)
            traceback.print_exc()

    print("=" * 50)
    print("PASSED:", passed)
    print("FAILED:", failed)
    print("PRODUCTION CHECKPOINTS: NOT TOUCHED")
    print("MODEL TRAINING: NOT STARTED")

    if failed:
        print("RESULT: FAILED - INVESTIGATION REQUIRED")
        raise SystemExit(1)

    print("RESULT: ALL ISOLATED TESTS PASSED")


if __name__ == "__main__":
    main()
