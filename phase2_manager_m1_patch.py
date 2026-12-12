import ast
import hashlib
import os
from pathlib import Path

SOURCE = Path("agent/manager.py")
BACKUP = Path(
    "backups/Safety-Correction-V1.1-Manager-M1-Baseline/manager.py"
)

EXPECTED_HASH = (
    "383C7F610572487012A4DD885300DDFEEB8BC5BD164EB509B05F8A2711B9646E"
)


def sha256(data):
    return hashlib.sha256(data).hexdigest().upper()


if not SOURCE.exists() or not BACKUP.exists():
    raise RuntimeError("Source or verified baseline backup is missing.")

original = SOURCE.read_bytes()
backup = BACKUP.read_bytes()

if sha256(original) != EXPECTED_HASH:
    raise RuntimeError("Source hash mismatch. Refusing to patch.")

if sha256(backup) != EXPECTED_HASH:
    raise RuntimeError("Baseline backup mismatch. Refusing to patch.")

source = original.decode("utf-8")

helper = '''    @staticmethod
    def _manifest_steps_from_plan(plan):
        """Build the Manifest V1 step map using Agent step-ID semantics."""
        if not isinstance(plan, list) or not all(
            isinstance(step, dict) for step in plan
        ):
            raise ValueError(
                "Manifest initialization requires dictionary plan steps."
            )

        manifest_steps = {}

        for index, step in enumerate(plan, start=1):
            step_id = str(step.get("step", index))
            action = step.get("action")

            if not step_id.strip() or len(step_id) > 128:
                raise ValueError("Invalid plan step identifier.")

            if step_id in manifest_steps:
                raise ValueError(
                    f"Duplicate plan step identifier: {step_id}"
                )

            if (
                not isinstance(action, str)
                or not action.strip()
                or len(action) > 128
            ):
                raise ValueError(
                    f"Invalid action for plan step {step_id}."
                )

            resource = {
                key: value
                for key, value in step.items()
                if key not in {"action", "step"}
            }

            manifest_steps[step_id] = {
                "action": action,
                "resource": resource,
                "status": "PENDING",
                "pre_execution_evidence": {},
                "post_execution_evidence": None,
            }

        return manifest_steps

'''

anchor = "    def _start_checkpoint(\n"

if source.count(anchor) != 1:
    raise RuntimeError("Unexpected _start_checkpoint anchor.")

source = source.replace(anchor, helper + anchor, 1)

existing_anchor = '''            execution_state = checkpoint["execution_state"]

            return {
'''

existing_replacement = '''            execution_state = checkpoint["execution_state"]

            # Existing tasks must have a valid Manifest. Never recreate a
            # missing Manifest during resume.
            manifest = manager.load_task_manifest(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            if manifest is None:
                raise ValueError(
                    "Resume blocked: task Manifest is missing. "
                    "Fail-closed reconciliation is required."
                )

            expected_plan_fingerprint = manager._fingerprint(plan)

            if (
                manifest.get("plan_fingerprint")
                != expected_plan_fingerprint
            ):
                raise ValueError(
                    "Resume blocked: Manifest plan fingerprint mismatch."
                )

            expected_manifest_steps = self._manifest_steps_from_plan(plan)
            actual_manifest_steps = manifest.get("steps", {})

            if set(actual_manifest_steps) != set(expected_manifest_steps):
                raise ValueError(
                    "Resume blocked: Manifest step identifiers mismatch."
                )

            for manifest_step_id, expected_step in (
                expected_manifest_steps.items()
            ):
                actual_step = actual_manifest_steps[manifest_step_id]

                if (
                    actual_step.get("action") != expected_step["action"]
                    or actual_step.get("resource")
                    != expected_step["resource"]
                ):
                    raise ValueError(
                        "Resume blocked: Manifest step definition mismatch "
                        f"for {manifest_step_id}."
                    )

            # This validates every historical journal/manifest binding and
            # checks that the latest Manifest is synchronized with the Journal.
            journal_events = manager.load_action_journal(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            manifest_hash = manager._manifest_fingerprint(manifest)

            return {
'''

if source.count(existing_anchor) != 1:
    raise RuntimeError("Unexpected existing-resume insertion anchor.")

source = source.replace(
    existing_anchor, existing_replacement, 1
)

return_anchor = '''                "checkpoint_revision": checkpoint.get("revision", 0),
                "resume_state": {
                    "plan": checkpoint["plan"],
                    "results": list(execution_state["results"]),
                },
                "results": list(execution_state["results"]),
            }
'''

return_replacement = '''                "checkpoint_revision": checkpoint.get("revision", 0),
                "manifest_revision": manifest["revision"],
                "manifest_sha256": manifest_hash,
                "plan_fingerprint": manifest["plan_fingerprint"],
                "journal_events": journal_events,
                "resume_state": {
                    "plan": checkpoint["plan"],
                    "results": list(execution_state["results"]),
                },
                "results": list(execution_state["results"]),
            }
'''

if source.count(return_anchor) != 1:
    raise RuntimeError("Unexpected resume-context insertion anchor.")

source = source.replace(return_anchor, return_replacement, 1)

new_task_anchor = '''        self._save_checkpoint(
            context,
            stage="STARTED",
            results=[],
            create_only=True,
        )

        return context
'''

new_task_replacement = '''        self._save_checkpoint(
            context,
            stage="STARTED",
            results=[],
            create_only=True,
        )

        # The initial Manifest must be durable before Agent execution.
        # If this save fails, _start_checkpoint raises and no executor runs.
        manifest_steps = self._manifest_steps_from_plan(plan)
        plan_fingerprint = manager._fingerprint(plan)

        manifest = manager.save_task_manifest(
            task_id,
            plan_fingerprint,
            manifest_steps,
            owner_id=owner_id,
            agent_id=agent_id,
            expected_revision=0,
        )

        # Validate the initial Manifest/Journal state before returning
        # an executable checkpoint context.
        journal_events = manager.load_action_journal(
            task_id,
            owner_id=owner_id,
            agent_id=agent_id,
        )

        if journal_events:
            raise ValueError(
                "New task unexpectedly contains action journal events."
            )

        context["manifest_revision"] = manifest["revision"]
        context["manifest_sha256"] = manager._manifest_fingerprint(
            manifest
        )
        context["plan_fingerprint"] = plan_fingerprint
        context["journal_events"] = journal_events

        return context
'''

if source.count(new_task_anchor) != 1:
    raise RuntimeError("Unexpected new-task insertion anchor.")

source = source.replace(new_task_anchor, new_task_replacement, 1)

# Verify the complete staged source before replacing the original.
ast.parse(source, filename=str(SOURCE))

if "_manifest_steps_from_plan" not in source:
    raise RuntimeError("Manifest helper insertion failed.")

if source.count("manager.save_task_manifest(") != 1:
    raise RuntimeError("Unexpected Manifest initialization call count.")

if source.count("manager.load_action_journal(") != 2:
    raise RuntimeError("Unexpected Journal validation call count.")

staged = SOURCE.with_name("manager.py.m1_staged")

if staged.exists():
    raise RuntimeError(
        "Staging file already exists. Inspect it before continuing."
    )

staged.write_text(source, encoding="utf-8", newline="\n")

if sha256(staged.read_bytes()) == EXPECTED_HASH:
    staged.unlink()
    raise RuntimeError("Patch produced no source changes.")

os.replace(staged, SOURCE)

updated_hash = sha256(SOURCE.read_bytes())

print("=" * 65)
print("MANAGER INTEGRATION V1 - M1 PATCH APPLIED")
print("=" * 65)
print("Baseline backup:", BACKUP)
print("Baseline SHA256:", EXPECTED_HASH)
print("Updated SHA256:", updated_hash)
print("Manifest initialization: ADDED")
print("Manifest resume validation: ADDED")
print("Journal integrity validation on resume: ADDED")
print("Checkpoint schema: UNCHANGED")
print("Manifest schema: UNCHANGED")
print("Agent source: NOT MODIFIED")
print("CheckpointManager source: NOT MODIFIED")
print("Production checkpoints: NOT TOUCHED")
print("V7.5 checkpoint: NOT TOUCHED")
print("Original datasets: NOT TOUCHED")
print("Model training: NOT STARTED")
print("=" * 65)
