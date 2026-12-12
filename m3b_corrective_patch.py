from pathlib import Path
import ast
import hashlib
import os
import shutil
import tempfile

ROOT = Path.cwd()

AGENT = ROOT / "agent" / "agent.py"
MANAGER = ROOT / "agent" / "manager.py"

EXPECTED = {
    AGENT: "33EF445C1D5429A5715921F4DC89FA4A8FCB851F5D5743BE7304FE8ECEB73082",
    MANAGER: "3D3434196576B9207F28F18F2BCB205B923080AFD49A569187F528775DA13835",
}

BASELINES = {
    AGENT: (
        ROOT / "backups" / "Safety-Correction-V1.1-M3B-Baseline"
        / "agent.py",
        "D52AC7C2A6579B9A2EE2170D7DE0AFA6482010B9150D65C7B78D1518B8D3FBF1",
    ),
    MANAGER: (
        ROOT / "backups" / "Safety-Correction-V1.1-M3B-Baseline"
        / "manager.py",
        "DB4CA8345C4627772D0A5238E2D81F52170E5C0D1D233A847ACA335984798FD9",
    ),
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def replace_exact(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one anchor, found {count}"
        )
    return source.replace(old, new, 1)

print("========== M3-B CORRECTIVE PATCH ==========")

for path, expected in EXPECTED.items():
    if not path.is_file():
        raise RuntimeError(f"Missing source: {path}")
    actual = sha(path)
    if actual != expected:
        raise RuntimeError(
            f"Source hash mismatch: {path}\n"
            f"Expected: {expected}\nActual:   {actual}"
        )
    print(f"[PASS] Source hash: {path.relative_to(ROOT)}")

for source, (backup, expected) in BASELINES.items():
    if not backup.is_file() or sha(backup) != expected:
        raise RuntimeError(f"Baseline backup mismatch: {backup}")
    print(f"[PASS] Baseline backup: {backup.relative_to(ROOT)}")

agent_text = AGENT.read_text(encoding="utf-8")
manager_text = MANAGER.read_text(encoding="utf-8")

# ---------------------------------------------------------
# AGENT: Protect terminal VERIFIED state before SKIPPED.
# ---------------------------------------------------------

old_agent_dependency = '''            # Dependencies must be verified before considering a resumed
            # result. A previously successful step cannot bypass a dependency
            # that failed during this execution attempt.
            dependencies = step.get("depends_on", [])
            if not isinstance(dependencies, (list, tuple, set)):
                dependencies = [dependencies]

            blocked_dependencies = [
                str(dependency)
                for dependency in dependencies
                if step_states.get(str(dependency)) != "VERIFIED"
            ]

            if blocked_dependencies:
                skipped_result = {
                    "status": "skipped",
                    "action": action,
                    "step": step_index,
                    "step_id": step_id,
                    "verified": False,
                    "verification_status": "SKIPPED",
                    "skipped_due_to": blocked_dependencies,
                    "verification_reason": (
                        "One or more explicit dependencies were not verified."
                    ),
                }

                results.append(skipped_result)
                step_states[step_id] = "SKIPPED"
                _emit_action_event(
                    step_id, action, "SKIPPED",
                    {"reason": "Dependency was not verified."},
                )
                _emit_checkpoint()
                return results

                _emit_progress(
                    "action_skipped",
                    f"Skipped {action}: dependency not verified",
                    {
                        "action": action,
                        "step": step_index,
                        "total_steps": total_steps,
                        "dependencies": blocked_dependencies,
                    },
                )
                continue
'''

new_agent_dependency = '''            # Dependencies must be verified before considering a resumed
            # result. Preserve terminal VERIFIED Journal history: it cannot
            # legally transition to SKIPPED.
            dependencies = step.get("depends_on", [])
            if not isinstance(dependencies, (list, tuple, set)):
                dependencies = [dependencies]

            blocked_dependencies = [
                str(dependency)
                for dependency in dependencies
                if step_states.get(str(dependency)) != "VERIFIED"
            ]

            if blocked_dependencies:
                if journal_status == "VERIFIED":
                    results.append({
                        "status": "blocked",
                        "action": action,
                        "step": step_index,
                        "step_id": step_id,
                        "verified": False,
                        "verification_status": "NEEDS_RECONCILIATION",
                        "reason": (
                            "A previously VERIFIED step has an unmet "
                            "dependency during resume. Terminal Journal "
                            "history was preserved."
                        ),
                    })
                    return results

                skipped_result = {
                    "status": "skipped",
                    "action": action,
                    "step": step_index,
                    "step_id": step_id,
                    "verified": False,
                    "verification_status": "SKIPPED",
                    "skipped_due_to": blocked_dependencies,
                    "verification_reason": (
                        "One or more explicit dependencies were not verified."
                    ),
                }

                results.append(skipped_result)
                step_states[step_id] = "SKIPPED"
                _emit_action_event(
                    step_id, action, "SKIPPED",
                    {"reason": "Dependency was not verified."},
                )
                _emit_checkpoint()
                return results
'''

agent_text = replace_exact(
    agent_text,
    old_agent_dependency,
    new_agent_dependency,
    "Agent first dependency block",
)

old_agent_duplicate = '''            dependencies = step.get("depends_on", [])
            if not isinstance(dependencies, (list, tuple, set)):
                dependencies = [dependencies]

            blocked_dependencies = [
                str(dependency)
                for dependency in dependencies
                if step_states.get(str(dependency)) != "VERIFIED"
            ]

            if blocked_dependencies:
                if journal_status == "VERIFIED":
                    results.append({
                        "status": "blocked",
                        "action": action,
                        "step": step_index,
                        "step_id": step_id,
                        "verified": False,
                        "verification_status": "NEEDS_RECONCILIATION",
                        "reason": (
                            "A previously VERIFIED step has an unmet "
                            "dependency during resume."
                        ),
                    })
                    return results

                skipped_result = {
                    "status": "skipped",
                    "action": action,
                    "step": step_index,
                    "step_id": step_id,
                    "verified": False,
                    "verification_status": "SKIPPED",
                    "skipped_due_to": blocked_dependencies,
                    "verification_reason": (
                        "One or more explicit dependencies were not verified."
                    ),
                }

                results.append(skipped_result)
                step_states[step_id] = "SKIPPED"
                _emit_action_event(
                    step_id, action, "SKIPPED",
                    {"reason": "Dependency was not verified."},
                )
                _emit_checkpoint()
                return results

                _emit_progress(
                    "action_skipped",
                    f"Skipped {action}: dependency not verified",
                    {
                        "action": action,
                        "step": step_index,
                        "total_steps": total_steps,
                        "dependencies": blocked_dependencies,
                    },
                )
                continue

'''

agent_text = replace_exact(
    agent_text,
    old_agent_duplicate,
    "",
    "Agent duplicate dependency block",
)

# ---------------------------------------------------------
# MANAGER: Make callback visible to the outer exception
# handler and reconcile unresolved Journal states.
# ---------------------------------------------------------

old_manager_init = '''        checkpoint_context = None
        callback_errors = []

        # Strict identity validation must happen before planning,
'''

new_manager_init = '''        checkpoint_context = None
        callback_errors = []
        action_journal_callback = None

        # Strict identity validation must happen before planning,
'''

manager_text = replace_exact(
    manager_text,
    old_manager_init,
    new_manager_init,
    "Manager callback initialization",
)

old_exception_anchor = '''            result.history.append({
                "stage": "MANAGER",
                "status": "error",
                "error": str(exc),
            })

            self._finalize_checkpoint(result, checkpoint_context)
'''

new_exception_anchor = '''            result.history.append({
                "stage": "MANAGER",
                "status": "error",
                "error": str(exc),
            })

            # An executor/verifier exception may leave a durable
            # IN_PROGRESS or ACTION_COMPLETED Journal state. Reconcile
            # only while the journal callback is still healthy.
            if (
                checkpoint_context is not None
                and not callback_errors
                and callable(action_journal_callback)
            ):
                journal_states = checkpoint_context.get(
                    "journal_step_states", {}
                )
                unresolved_states = {
                    "IN_PROGRESS",
                    "ACTION_COMPLETED",
                }

                unresolved_items = [
                    (step_id, state)
                    for step_id, state in journal_states.items()
                    if state in unresolved_states
                ]

                if unresolved_items:
                    try:
                        active_plan = checkpoint_context.get("plan")
                        if not isinstance(active_plan, list):
                            raise ValueError(
                                "Checkpoint plan is unavailable for "
                                "exception reconciliation."
                            )

                        plan_by_id = {
                            str(step.get("step", index)): step
                            for index, step in enumerate(
                                active_plan, start=1
                            )
                            if isinstance(step, dict)
                        }

                        for unresolved_id, unresolved_status in unresolved_items:
                            unresolved_step = plan_by_id.get(unresolved_id)

                            if not isinstance(unresolved_step, dict):
                                raise ValueError(
                                    "Unresolved Journal step is absent "
                                    "from the checkpoint plan."
                                )

                            unresolved_action = unresolved_step.get("action")
                            if not isinstance(unresolved_action, str):
                                raise ValueError(
                                    "Unresolved Journal action is invalid."
                                )

                            action_journal_callback(
                                unresolved_id,
                                unresolved_action,
                                "NEEDS_RECONCILIATION",
                                {
                                    "reason": (
                                        "Manager caught an exception while "
                                        "the action outcome was unresolved."
                                    ),
                                    "exception_type": type(exc).__name__,
                                },
                            )

                        result.status = "NEEDS_RECONCILIATION"
                        result.history.append({
                            "stage": "GLOBAL_STOP",
                            "status": "NEEDS_RECONCILIATION",
                            "reason": (
                                "Executor or verification raised an "
                                "exception while a Journal action was "
                                "unresolved. Automatic retry is prohibited."
                            ),
                        })

                    except Exception as reconciliation_exc:
                        result.status = "ERROR"
                        result.checkpoint_status = "ERROR"
                        result.checkpoint_error = (
                            "Exception reconciliation failed: "
                            f"{reconciliation_exc}"
                        )
                        result.history.append({
                            "stage": "GLOBAL_STOP",
                            "status": "reconciliation_persistence_error",
                        })

            self._finalize_checkpoint(result, checkpoint_context)
'''

manager_text = replace_exact(
    manager_text,
    old_exception_anchor,
    new_exception_anchor,
    "Manager outer exception handler",
)

# ---------------------------------------------------------
# Stage, syntax-check, and verify both before replacement.
# ---------------------------------------------------------

prepatch_dir = (
    ROOT / "backups" / "Safety-Correction-V1.1-M3B-Correction-PrePatch"
)
prepatch_dir.mkdir(parents=True, exist_ok=True)

prepatch_files = {
    AGENT: prepatch_dir / "agent.py",
    MANAGER: prepatch_dir / "manager.py",
}

for source, backup in prepatch_files.items():
    current_hash = sha(source)
    expected_hash = EXPECTED[source]

    if current_hash != expected_hash:
        raise RuntimeError(f"Source changed during patch preparation: {source}")

    if backup.exists():
        if sha(backup) != expected_hash:
            raise RuntimeError(
                f"Existing pre-patch backup has unexpected hash: {backup}"
            )
    else:
        shutil.copy2(source, backup)

    if sha(backup) != expected_hash:
        raise RuntimeError(f"Pre-patch backup verification failed: {backup}")

print("[PASS] Pre-patch backups verified")

staging_root = Path(tempfile.mkdtemp(
    prefix="m3b_correction_stage_",
    dir=str(ROOT),
))

staged = {
    AGENT: staging_root / "agent.py",
    MANAGER: staging_root / "manager.py",
}

try:
    staged[AGENT].write_text(agent_text, encoding="utf-8")
    staged[MANAGER].write_text(manager_text, encoding="utf-8")

    for source, stage_path in staged.items():
        ast.parse(stage_path.read_text(encoding="utf-8"))
        print(f"[PASS] Staged syntax: {source.relative_to(ROOT)}")

    if "action_journal_callback = None" not in manager_text:
        raise RuntimeError("Manager callback initialization missing")

    if "Exception reconciliation failed:" not in manager_text:
        raise RuntimeError("Manager reconciliation handler missing")

    if "Terminal Journal history was preserved." not in agent_text:
        raise RuntimeError("Agent VERIFIED dependency guard missing")

    print("[PASS] Staged patch content verified")

    replaced = []
    try:
        for source, stage_path in staged.items():
            os.replace(stage_path, source)
            replaced.append(source)
            print(f"[APPLIED] {source.relative_to(ROOT)}")
    except Exception:
        for source in reversed(replaced):
            shutil.copy2(prepatch_files[source], source)
        raise

    for source in staged:
        ast.parse(source.read_text(encoding="utf-8"))
        print(f"[PASS] Final syntax: {source.relative_to(ROOT)}")
        print(f"SHA256 {source.name}: {sha(source)}")

    print("M3-B CORRECTIVE PATCH RESULT: APPLIED")
    print("Files modified: agent/agent.py, agent/manager.py")
    print("CheckpointManager: UNCHANGED")
    print("Orchestrator: UNCHANGED")
    print("Training: NOT STARTED")

finally:
    shutil.rmtree(staging_root, ignore_errors=True)

