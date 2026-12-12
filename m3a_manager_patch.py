from pathlib import Path
import hashlib
import os
import py_compile
import sys

SOURCE = Path("agent/manager.py")
BACKUP = Path("backups/Safety-Correction-V1.1-M3-Baseline/manager.py")

EXPECTED_SOURCE = "B16A34832231B4BA5060CC0727A9EB520B936083A1C6B294D6222FE9CE06485F"
EXPECTED_BACKUP = EXPECTED_SOURCE

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

def replace_exact(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}. No patch applied."
        )
    return source.replace(old, new, 1)

print("========== M3-A MANAGER PATCH ==========")

if not SOURCE.is_file() or not BACKUP.is_file():
    raise SystemExit("Source or verified M3 baseline backup is missing.")

if sha256(SOURCE) != EXPECTED_SOURCE:
    raise SystemExit("Source hash mismatch. Refusing to patch.")

if sha256(BACKUP) != EXPECTED_BACKUP:
    raise SystemExit("Baseline backup hash mismatch. Refusing to patch.")

original = SOURCE.read_text(encoding="utf-8")
updated = original

helper_anchor = "    def _start_checkpoint(\n"
helper = '''    @staticmethod
    def _journal_step_states_from_history(manifest, journal_events):
        """Build authoritative per-step states from validated Journal history."""

        manifest_steps = manifest.get("steps")
        if not isinstance(manifest_steps, dict):
            raise ValueError("Manifest steps are invalid.")

        if not isinstance(journal_events, list):
            raise ValueError("Journal events are invalid.")

        latest_events = {}

        for event in journal_events:
            if not isinstance(event, dict):
                raise ValueError("Journal contains an invalid event.")

            step_id = event.get("step_id")
            action = event.get("action")
            status = event.get("status")

            if not isinstance(step_id, str) or step_id not in manifest_steps:
                raise ValueError("Journal references an unknown Manifest step.")

            manifest_step = manifest_steps[step_id]
            if not isinstance(manifest_step, dict):
                raise ValueError("Manifest step definition is invalid.")

            if manifest_step.get("action") != action:
                raise ValueError(
                    f"Journal action does not match Manifest step {step_id}."
                )

            if not isinstance(status, str):
                raise ValueError("Journal step status is invalid.")

            latest_events[step_id] = event

        step_states = {}

        for step_id, manifest_step in manifest_steps.items():
            latest_event = latest_events.get(step_id)
            journal_status = (
                latest_event.get("status")
                if latest_event is not None
                else "PENDING"
            )

            if manifest_step.get("status") != journal_status:
                raise ValueError(
                    "Manifest step status does not match Journal history "
                    f"for step {step_id}."
                )

            step_states[str(step_id)] = journal_status

        return step_states

'''

updated = replace_exact(
    updated,
    helper_anchor,
    helper + helper_anchor,
    "Insert Journal state helper",
)

old_resume_hash = '''            manifest_hash = manager._manifest_fingerprint(manifest)

            return {
'''
new_resume_hash = '''            journal_step_states = self._journal_step_states_from_history(
                manifest,
                journal_events,
            )

            manifest_hash = manager._manifest_fingerprint(manifest)

            return {
'''
updated = replace_exact(
    updated,
    old_resume_hash,
    new_resume_hash,
    "Derive resume Journal states",
)

old_resume_context = '''                "plan_fingerprint": manifest["plan_fingerprint"],
                "journal_events": journal_events,
                "resume_state": {
                    "plan": checkpoint["plan"],
                    "results": list(execution_state["results"]),
                },
'''
new_resume_context = '''                "plan_fingerprint": manifest["plan_fingerprint"],
                "journal_events": journal_events,
                "journal_step_states": journal_step_states,
                "resume_state": {
                    "plan": checkpoint["plan"],
                    "results": list(execution_state["results"]),
                    "journal_step_states": dict(journal_step_states),
                    "journal_events": list(journal_events),
                },
'''
updated = replace_exact(
    updated,
    old_resume_context,
    new_resume_context,
    "Include Journal state in resumed context",
)

old_new_task_context = '''        context["plan_fingerprint"] = plan_fingerprint
        context["journal_events"] = journal_events

        return context
'''
new_new_task_context = '''        context["plan_fingerprint"] = plan_fingerprint
        context["journal_events"] = journal_events
        context["journal_step_states"] = (
            self._journal_step_states_from_history(
                manifest,
                journal_events,
            )
        )

        return context
'''
updated = replace_exact(
    updated,
    old_new_task_context,
    new_new_task_context,
    "Initialize new-task Journal states",
)

old_callback_context = '''                    checkpoint_context["journal_events"] = (
                        current_events + [appended_event]
                    )

                except Exception as exc:
'''
new_callback_context = '''                    checkpoint_context["journal_events"] = (
                        current_events + [appended_event]
                    )
                    checkpoint_context["journal_step_states"][
                        normalized_step_id
                    ] = status

                except Exception as exc:
'''
updated = replace_exact(
    updated,
    old_callback_context,
    new_callback_context,
    "Update in-memory Journal state after durable append",
)

old_retry_state = '''                    current_resume_state = {
                        "plan": current_plan,
                        "results": list(checkpoint_context["results"]),
                    }
'''
new_retry_state = '''                    current_resume_state = {
                        "plan": current_plan,
                        "results": list(checkpoint_context["results"]),
                        "journal_step_states": dict(
                            checkpoint_context["journal_step_states"]
                        ),
                        "journal_events": list(
                            checkpoint_context["journal_events"]
                        ),
                    }
'''
updated = replace_exact(
    updated,
    old_retry_state,
    new_retry_state,
    "Include latest Journal state in retry handoff",
)

if updated == original:
    raise SystemExit("No source changes produced. Refusing to continue.")

stage = SOURCE.with_name("manager.py.m3a_staging")
if stage.exists():
    raise SystemExit(f"Staging file already exists: {stage}")

try:
    stage.write_text(updated, encoding="utf-8", newline="")
    py_compile.compile(str(stage), doraise=True)

    staged_hash = sha256(stage)
    print("[PASS] Exact patch anchors verified")
    print("[PASS] Staging source created")
    print("[PASS] Python syntax validation")
    print(f"Staged SHA256: {staged_hash}")

    if sha256(SOURCE) != EXPECTED_SOURCE:
        raise RuntimeError("Source changed during patch preparation.")

    os.replace(stage, SOURCE)

    actual_hash = sha256(SOURCE)
    print(f"Updated manager.py SHA256: {actual_hash}")
    print("[PASS] M3-A Manager patch applied")

except Exception:
    if stage.exists():
        stage.unlink()
    raise

print("========================================")
