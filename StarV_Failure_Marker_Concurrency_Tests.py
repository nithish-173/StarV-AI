import hashlib
import multiprocessing as mp
import tempfile
from pathlib import Path
import traceback

ROOT = Path.cwd()
EXPECTED_MANAGER_HASH = "195DC7E9555C6C62F95ACE22F8CD21A4F9DF4E4CAA70D4E6D39EF197317E021D"
EXPECTED_CHECKPOINT_HASH = "9F10F840601312C931354B6EA9E260CABFEEAEDBB0ADBF8A71E0772B8787AFCD"

def verify_source_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(
            f"Source hash mismatch: {path}\\nExpected: {expected}\\nActual: {actual}"
        )
    return actual

MANAGER_HASH = verify_source_hash(
    ROOT / "agent" / "manager.py", EXPECTED_MANAGER_HASH
)
CHECKPOINT_HASH = verify_source_hash(
    ROOT / "agent" / "checkpoint_manager.py", EXPECTED_CHECKPOINT_HASH
)

from agent.manager import Manager
from agent.checkpoint_manager import CheckpointManager

OWNER_ID = 7319
AGENT_ID = "starv_failure_marker_concurrency_test"
REQUEST = "StarV isolated Failure Marker concurrency test"
PLAN = [{
    "step": "step_1",
    "action": "create_file",
    "path": "must_not_be_created.txt",
    "content": "fake side effect",
}]

def _fake_executor_factory(side_effects):
    def fake_executor(plan, resume_state, checkpoint_callback,
                      execution_context, journal_callback):
        # The side effect is deliberately counted only AFTER the durable
        # IN_PROGRESS journal callback succeeds.
        journal_callback("step_1", "create_file", "IN_PROGRESS",
                         {"test": "concurrency"})
        with side_effects.get_lock():
            side_effects.value += 1
        return [{
            "status": "success",
            "action": "create_file",
            "step_id": "step_1",
            "verification_status": "VERIFIED",
            "verified": True,
        }]
    return fake_executor

def _worker_resume_to_executor_race(root, task_id, paused, release,
                                     side_effects, output):
    try:
        cm = CheckpointManager(Path(root) / "checkpoints")
        manager = Manager(
            checkpoint_manager=cm,
            checkpoint_executor=_fake_executor_factory(side_effects),
        )
        original_start = manager._start_checkpoint

        def paused_start(*args, **kwargs):
            context = original_start(*args, **kwargs)
            paused.set()
            if not release.wait(15):
                raise TimeoutError("Parent did not release resume race.")
            return context

        manager._start_checkpoint = paused_start
        result = manager.run(
            REQUEST, prepared_plan=PLAN, task_id=task_id,
            owner_id=OWNER_ID, agent_id=AGENT_ID,
            require_existing_checkpoint=True,
        )
        output.put({
            "status": result.status,
            "error": result.error,
            "attempts": result.attempts,
        })
    except Exception:
        output.put({"worker_exception": traceback.format_exc()})

def _worker_manifest_to_journal_race(root, task_id, paused, release,
                                     side_effects, output):
    try:
        cm = CheckpointManager(Path(root) / "checkpoints")
        original_save = cm.save_task_manifest
        pause_once = {"done": False}

        def paused_save(*args, **kwargs):
            manifest = original_save(*args, **kwargs)
            if kwargs.get("expected_revision") == 1 and not pause_once["done"]:
                pause_once["done"] = True
                paused.set()
                if not release.wait(15):
                    raise TimeoutError("Parent did not release manifest race.")
            return manifest

        cm.save_task_manifest = paused_save
        manager = Manager(
            checkpoint_manager=cm,
            checkpoint_executor=_fake_executor_factory(side_effects),
        )
        result = manager.run(
            REQUEST, prepared_plan=PLAN, task_id=task_id,
            owner_id=OWNER_ID, agent_id=AGENT_ID,
        )
        output.put({
            "status": result.status,
            "error": result.error,
            "attempts": result.attempts,
        })
    except Exception:
        output.put({"worker_exception": traceback.format_exc()})

def _wait_for_pause(process, event, label):
    if not event.wait(15):
        process.terminate()
        process.join(5)
        raise AssertionError(f"{label}: worker did not reach synchronization point")
    if not process.is_alive():
        raise AssertionError(f"{label}: worker exited before parent released it")

def test_resume_to_executor_marker_race(tmp_path):
    root = str(tmp_path)
    task_id = "starv_race_resume_executor"
    cm = CheckpointManager(Path(root) / "checkpoints")
    setup_manager = Manager(
        checkpoint_manager=cm,
        checkpoint_executor=lambda *a, **k: [],
    )
    setup_manager._start_checkpoint(
        task_id, REQUEST, PLAN, OWNER_ID, AGENT_ID
    )
    checkpoint = cm.load(task_id, owner_id=OWNER_ID, agent_id=AGENT_ID)
    assert checkpoint is not None

    ctx = mp.get_context("spawn")
    paused, release = ctx.Event(), ctx.Event()
    side_effects = ctx.Value("i", 0)
    output = ctx.Queue()
    process = ctx.Process(
        target=_worker_resume_to_executor_race,
        args=(root, task_id, paused, release, side_effects, output),
    )
    process.start()
    try:
        _wait_for_pause(process, paused, "resume-to-executor race")
        cm.create_failure_marker(
            task_id,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=checkpoint["revision"],
            failure_stage="CONCURRENCY_TEST",
            failure_type="InjectedMarkerRace",
            failure_message="Marker created after resume validation.",
        )
    finally:
        release.set()
        process.join(20)
        if process.is_alive():
            process.terminate()
            process.join(5)

    assert process.exitcode == 0, f"worker exit={process.exitcode}"
    result = output.get(timeout=3)
    assert "worker_exception" not in result, result
    assert result["status"] == "ERROR", result
    assert side_effects.value == 0, side_effects.value
    marker = cm.load_failure_marker(
        task_id, owner_id=OWNER_ID, agent_id=AGENT_ID
    )
    assert marker is not None
    print("PASS: resume-to-executor race blocked before side effect")

def test_manifest_to_journal_marker_race(tmp_path):
    root = str(tmp_path)
    task_id = "starv_race_manifest_journal"
    cm = CheckpointManager(Path(root) / "checkpoints")

    ctx = mp.get_context("spawn")
    paused, release = ctx.Event(), ctx.Event()
    side_effects = ctx.Value("i", 0)
    output = ctx.Queue()
    process = ctx.Process(
        target=_worker_manifest_to_journal_race,
        args=(root, task_id, paused, release, side_effects, output),
    )
    process.start()
    try:
        _wait_for_pause(process, paused, "manifest-to-journal race")
        checkpoint = cm.load(
            task_id, owner_id=OWNER_ID, agent_id=AGENT_ID
        )
        assert checkpoint is not None
        cm.create_failure_marker(
            task_id,
            owner_id=OWNER_ID,
            agent_id=AGENT_ID,
            expected_revision=checkpoint["revision"],
            failure_stage="CONCURRENCY_TEST",
            failure_type="InjectedMarkerRace",
            failure_message="Marker created between manifest save and journal append.",
        )
    finally:
        release.set()
        process.join(20)
        if process.is_alive():
            process.terminate()
            process.join(5)

    assert process.exitcode == 0, f"worker exit={process.exitcode}"
    result = output.get(timeout=3)
    assert "worker_exception" not in result, result
    assert result["status"] == "ERROR", result
    assert side_effects.value == 0, side_effects.value
    marker = cm.load_failure_marker(
        task_id, owner_id=OWNER_ID, agent_id=AGENT_ID
    )
    assert marker is not None

    # load_action_journal is intentionally tested independently of the marker
    # gate: it must detect the persisted manifest revision with no matching
    # journal event after the append was blocked.
    try:
        cm.load_action_journal(
            task_id, owner_id=OWNER_ID, agent_id=AGENT_ID
        )
    except ValueError as exc:
        assert "unjournaled revision" in str(exc).lower(), str(exc)
    else:
        raise AssertionError("Manifest/Journal mismatch was not rejected.")

    # Normal resume must be stopped by the still-present Failure Marker.
    resume_manager = Manager(
        checkpoint_manager=cm,
        checkpoint_executor=lambda *a, **k: [],
    )
    try:
        resume_manager._start_checkpoint(
            task_id, REQUEST, PLAN, OWNER_ID, AGENT_ID,
            require_existing_checkpoint=True,
        )
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("Resume accepted a task with a Failure Marker.")

    print("PASS: manifest-to-journal race blocked append and resume")

def main():
    with tempfile.TemporaryDirectory(prefix="starv_failure_marker_races_") as root:
        print("Temporary test root:", root)
        test_resume_to_executor_marker_race(root)
        test_manifest_to_journal_marker_race(root)
        print("FAILURE MARKER CONCURRENCY TESTS: 2/2 PASS")
        print("Storage: TemporaryDirectory only")
        print("Production source files modified: NONE")
        print("Checkpoints/datasets/benchmarks outside temp root: untouched")
        print("Model training: NOT RUN")

if __name__ == "__main__":
    mp.freeze_support()
    main()
