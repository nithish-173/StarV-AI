from pathlib import Path
import hashlib
import os
import tempfile

source = Path("agent/manager.py")
backup = Path("backups/Safety-Correction-V1.1-Manager-M2-Baseline/manager.py")

EXPECTED_HASH = "72AAEB2D0F7D5139D7F01DEE2C8469EACB2D35F450E8F836D130ED6BDBA806DE"

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

if not source.is_file() or not backup.is_file():
    raise SystemExit("ABORT: Source or baseline backup missing.")

if sha256(source) != EXPECTED_HASH:
    raise SystemExit("ABORT: Source hash mismatch. No changes made.")

if sha256(backup) != EXPECTED_HASH:
    raise SystemExit("ABORT: Baseline backup hash mismatch. No changes made.")

text = source.read_text(encoding="utf-8")

old = '''            def action_journal_callback(
                step_id,
                action,
                status,
                details=None,
            ):
                if checkpoint_context is None:
                    return

                try:
                    self.checkpoint_manager.append_action_event(
                        task_id=checkpoint_context["task_id"],
                        step_id=str(step_id),
                        action=str(action),
                        status=status,
                        owner_id=checkpoint_context["owner_id"],
                        agent_id=checkpoint_context["agent_id"],
                        details=details if details is not None else {},
                    )
                except Exception as exc:
                    callback_errors.append(
                        f"Action journal persistence failed: {exc}"
                    )
                    raise RuntimeError(
                        "Action journal persistence failed; "
                        "the action must not continue."
                    ) from exc
'''

new = '''            def action_journal_callback(
                step_id,
                action,
                status,
                details=None,
            ):
                if checkpoint_context is None:
                    return

                try:
                    normalized_step_id = str(step_id)
                    normalized_action = str(action)

                    if details is None:
                        event_details = {}
                    elif isinstance(details, dict):
                        event_details = dict(details)
                    else:
                        raise ValueError(
                            "Action journal details must be a dictionary."
                        )

                    if status not in self.checkpoint_manager.JOURNAL_STATUSES:
                        raise ValueError(
                            "Unsupported action journal status."
                        )

                    current_manifest = (
                        self.checkpoint_manager.load_task_manifest(
                            checkpoint_context["task_id"],
                            owner_id=checkpoint_context["owner_id"],
                            agent_id=checkpoint_context["agent_id"],
                            expected_revision=checkpoint_context[
                                "manifest_revision"
                            ],
                            expected_sha256=checkpoint_context[
                                "manifest_sha256"
                            ],
                        )
                    )

                    if current_manifest is None:
                        raise RuntimeError(
                            "Task Manifest is missing."
                        )

                    if (
                        current_manifest.get("plan_fingerprint")
                        != checkpoint_context["plan_fingerprint"]
                    ):
                        raise RuntimeError(
                            "Manifest plan fingerprint changed."
                        )

                    current_events = (
                        self.checkpoint_manager.load_action_journal(
                            checkpoint_context["task_id"],
                            owner_id=checkpoint_context["owner_id"],
                            agent_id=checkpoint_context["agent_id"],
                        )
                    )

                    if current_events != checkpoint_context["journal_events"]:
                        raise RuntimeError(
                            "Journal changed outside the active execution context."
                        )

                    manifest_steps = current_manifest.get("steps")
                    if not isinstance(manifest_steps, dict):
                        raise ValueError(
                            "Manifest steps are invalid."
                        )

                    manifest_step = manifest_steps.get(
                        normalized_step_id
                    )

                    if not isinstance(manifest_step, dict):
                        raise ValueError(
                            "Action step is missing from the Manifest."
                        )

                    if manifest_step.get("action") != normalized_action:
                        raise ValueError(
                            "Action does not match the Manifest step."
                        )

                    manifest_step["status"] = status

                    evidence_key = (
                        "pre_execution_evidence"
                        if status in {
                            "IN_PROGRESS",
                            "BLOCKED",
                            "SKIPPED",
                        }
                        else "post_execution_evidence"
                    )

                    existing_evidence = manifest_step.get(evidence_key)

                    if existing_evidence is None:
                        existing_evidence = {}

                    if not isinstance(existing_evidence, dict):
                        raise ValueError(
                            "Manifest evidence field is invalid."
                        )

                    updated_evidence = dict(existing_evidence)
                    evidence_history = updated_evidence.get(
                        "journal_events",
                        [],
                    )

                    if not isinstance(evidence_history, list):
                        raise ValueError(
                            "Manifest evidence history is invalid."
                        )

                    updated_evidence["journal_events"] = (
                        list(evidence_history)
                        + [{
                            "status": status,
                            "details": event_details,
                        }]
                    )

                    manifest_step[evidence_key] = updated_evidence

                    updated_manifest = (
                        self.checkpoint_manager.save_task_manifest(
                            checkpoint_context["task_id"],
                            checkpoint_context["plan_fingerprint"],
                            manifest_steps,
                            owner_id=checkpoint_context["owner_id"],
                            agent_id=checkpoint_context["agent_id"],
                            expected_revision=checkpoint_context[
                                "manifest_revision"
                            ],
                        )
                    )

                    next_revision = updated_manifest["revision"]
                    next_sha256 = (
                        self.checkpoint_manager._manifest_fingerprint(
                            updated_manifest
                        )
                    )

                    appended_event = (
                        self.checkpoint_manager.append_action_event(
                            task_id=checkpoint_context["task_id"],
                            step_id=normalized_step_id,
                            action=normalized_action,
                            status=status,
                            owner_id=checkpoint_context["owner_id"],
                            agent_id=checkpoint_context["agent_id"],
                            manifest_revision=next_revision,
                            manifest_sha256=next_sha256,
                            details=event_details,
                        )
                    )

                    # Update in-memory context only after durable journal append.
                    checkpoint_context["manifest_revision"] = next_revision
                    checkpoint_context["manifest_sha256"] = next_sha256
                    checkpoint_context["journal_events"] = (
                        current_events + [appended_event]
                    )

                except Exception as exc:
                    callback_errors.append(
                        f"Action journal persistence failed: {exc}"
                    )
                    raise RuntimeError(
                        "Action journal persistence failed; "
                        "the action must not continue."
                    ) from exc
'''

count = text.count(old)
if count != 1:
    raise SystemExit(
        f"ABORT: Expected exactly one callback block; found {count}. "
        "No changes made."
    )

updated = text.replace(old, new, 1)

try:
    compile(updated, str(source), "exec")
except SyntaxError as exc:
    raise SystemExit(
        f"ABORT: Patched source syntax validation failed: {exc}"
    )

fd, temp_name = tempfile.mkstemp(
    prefix="manager_m2_",
    suffix=".tmp",
    dir=str(source.parent),
)

try:
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
        handle.write(updated)
        handle.flush()
        os.fsync(handle.fileno())

    staged = Path(temp_name)

    if sha256(staged) == EXPECTED_HASH:
        raise SystemExit("ABORT: Staged file unexpectedly unchanged.")

    os.replace(staged, source)

finally:
    if os.path.exists(temp_name):
        os.unlink(temp_name)

print("M2 PATCH: APPLIED")
print("SOURCE SHA256:", sha256(source))
print("BASELINE BACKUP SHA256:", sha256(backup))
print("PYTHON SYNTAX: PASS")
print("PATCH SCOPE: agent/manager.py only")
