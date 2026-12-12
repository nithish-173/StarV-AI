import hashlib
import json
import tempfile
from pathlib import Path

from agent.checkpoint_manager import CheckpointManager

EXPECTED_SOURCE_HASH = (
    "C0F51928BE26B3455257D6BFBD6330E39B7C99968932B293"
    "D27DDA6A39BA8C7E"
)

OWNER_ID = 91001
AGENT_ID = "batch3-integrity-agent"
TASK_ID = "batch3-integrity-task"
PLAN_FINGERPRINT = "a" * 64
STEP_ID = "step-1"
ACTION = "test_action"

passed = 0
failed = 0


def verify_source():
    actual = hashlib.sha256(
        Path("agent/checkpoint_manager.py").read_bytes()
    ).hexdigest().upper()

    if actual != EXPECTED_SOURCE_HASH:
        raise RuntimeError(
            f"Source hash mismatch: {actual}"
        )


def create_steps(status="PENDING"):
    return {
        STEP_ID: {
            "action": ACTION,
            "resource": {},
            "status": status,
            "pre_execution_evidence": {},
            "post_execution_evidence": None,
        }
    }


def prepare_manager(root):
    manager = CheckpointManager(checkpoint_dir=root)

    manager.save_task_manifest(
        TASK_ID,
        PLAN_FINGERPRINT,
        create_steps(),
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
        expected_revision=0,
    )

    manager.save_task_manifest(
        TASK_ID,
        PLAN_FINGERPRINT,
        create_steps(),
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
        expected_revision=1,
    )

    manifest = manager.load_task_manifest(
        TASK_ID,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
    )

    return manager, manifest


def append_valid_event(manager, manifest):
    manager.append_action_event(
        TASK_ID,
        STEP_ID,
        ACTION,
        "PENDING",
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
        manifest_revision=manifest["revision"],
        manifest_sha256=manager._manifest_fingerprint(manifest),
        details={},
    )


def seed_valid_journal(root):
    manager, manifest = prepare_manager(root)
    append_valid_event(manager, manifest)
    return manager, manager._journal_path(
        TASK_ID, OWNER_ID, AGENT_ID
    )


def expect_rejection(callback, label):
    try:
        callback()
    except Exception:
        return
    raise AssertionError(
        f"{label}: expected rejection, but operation succeeded"
    )


def load_journal(manager):
    return manager.load_action_journal(
        TASK_ID,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
    )


def test_incomplete_final_record(root):
    manager, path = seed_valid_journal(root)

    with path.open("ab") as handle:
        handle.write(b'{"incomplete":')

    expect_rejection(
        lambda: load_journal(manager),
        "Incomplete final record",
    )


def test_invalid_utf8(root):
    manager, path = seed_valid_journal(root)

    with path.open("ab") as handle:
        handle.write(b"\xff\xfe\n")

    expect_rejection(
        lambda: load_journal(manager),
        "Invalid UTF-8",
    )


def test_empty_record(root):
    manager, path = seed_valid_journal(root)

    with path.open("ab") as handle:
        handle.write(b"\n")

    expect_rejection(
        lambda: load_journal(manager),
        "Empty journal record",
    )


def test_invalid_json(root):
    manager, path = seed_valid_journal(root)

    with path.open("ab") as handle:
        handle.write(b"{invalid-json}\n")

    expect_rejection(
        lambda: load_journal(manager),
        "Invalid JSON",
    )


def test_invalid_sequence(root):
    manager, path = seed_valid_journal(root)

    event = json.loads(
        path.read_text(encoding="utf-8").splitlines()[0]
    )
    event["sequence"] = 99

    path.write_text(
        json.dumps(event, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    expect_rejection(
        lambda: load_journal(manager),
        "Invalid sequence",
    )


def test_invalid_transition(root):
    manager, manifest = prepare_manager(root)
    append_valid_event(manager, manifest)

    manager.save_task_manifest(
        TASK_ID,
        PLAN_FINGERPRINT,
        create_steps("FAILED"),
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
        expected_revision=2,
    )

    latest = manager.load_task_manifest(
        TASK_ID,
        owner_id=OWNER_ID,
        agent_id=AGENT_ID,
    )

    expect_rejection(
        lambda: manager.append_action_event(
            TASK_ID,
            STEP_ID,
            ACTION,
            "FAILED",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            manifest_revision=latest["revision"],
            manifest_sha256=manager._manifest_fingerprint(latest),
            details={},
        ),
        "Invalid state transition",
    )


def test_oversized_details(root):
    manager, manifest = prepare_manager(root)

    expect_rejection(
        lambda: manager.append_action_event(
            TASK_ID,
            STEP_ID,
            ACTION,
            "PENDING",
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            manifest_revision=manifest["revision"],
            manifest_sha256=manager._manifest_fingerprint(manifest),
            details={"payload": "X" * (65 * 1024)},
        ),
        "Oversized journal details",
    )


def test_identity_mismatch(root):
    manager, path = seed_valid_journal(root)

    original = json.loads(
        path.read_text(encoding="utf-8").splitlines()[0]
    )

    for field, wrong_value in (
        ("owner_id", OWNER_ID + 1),
        ("agent_id", "different-agent"),
        ("task_id", "different-task"),
    ):
        altered = dict(original)
        altered[field] = wrong_value

        path.write_text(
            json.dumps(altered, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        expect_rejection(
            lambda: load_journal(manager),
            f"Identity mismatch: {field}",
        )

        path.write_text(
            json.dumps(original, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


tests = [
    ("Incomplete final journal record", test_incomplete_final_record),
    ("Invalid UTF-8 rejection", test_invalid_utf8),
    ("Empty journal record rejection", test_empty_record),
    ("Invalid JSON rejection", test_invalid_json),
    ("Invalid sequence rejection", test_invalid_sequence),
    ("Invalid state transition rejection", test_invalid_transition),
    ("Oversized details rejection", test_oversized_details),
    ("Owner/agent/task identity mismatch", test_identity_mismatch),
]


def main():
    global passed, failed

    verify_source()

    print("=" * 65)
    print("PHASE 2 - JOURNAL/MANIFEST BINDING V1")
    print("ISOLATED TEST BATCH 3 - JOURNAL INTEGRITY")
    print("=" * 65)

    for name, test in tests:
        try:
            with tempfile.TemporaryDirectory(
                prefix="PersonalAI_Phase2_Batch3_"
            ) as temp_dir:
                test(Path(temp_dir))

            passed += 1
            print(f"[PASS] {name}")

        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}")
            print(f"       {type(exc).__name__}: {exc}")

    print("=" * 65)
    print(f"PASSED: {passed}")
    print(f"FAILED: {failed}")
    print("PRODUCTION CHECKPOINTS: NOT TOUCHED")
    print("V7.5 CHECKPOINT: NOT TOUCHED")
    print("ORIGINAL DATASETS: NOT TOUCHED")
    print("MODEL TRAINING: NOT STARTED")
    print("=" * 65)

    if failed == 0:
        print("RESULT: ALL BATCH 3 TESTS PASSED")
    else:
        print("RESULT: BATCH 3 NEEDS INVESTIGATION")


if __name__ == "__main__":
    main()
