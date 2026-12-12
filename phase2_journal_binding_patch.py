
import hashlib
import os
import py_compile
import shutil
import tempfile
from pathlib import Path

ROOT = Path.cwd()
SOURCE = ROOT / "agent" / "checkpoint_manager.py"
BACKUP_DIR = ROOT / "backups" / "Safety-Correction-V1.1-Phase2-PrePatch"
BACKUP = BACKUP_DIR / "checkpoint_manager.py"

EXPECTED_SHA256 = (
    "95A417AA890D2D5B3BE7E96C5AE3A76CB9518F6D12A931834D1F5B82A3190506"
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replace_once(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}."
        )
    return source.replace(old, new, 1)


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    actual_hash = sha256(SOURCE)
    if actual_hash.lower() != EXPECTED_SHA256.lower():
        raise RuntimeError(
            "Source baseline mismatch. No changes made.\n"
            f"Expected: {EXPECTED_SHA256}\n"
            f"Actual:   {actual_hash}"
        )

    if BACKUP.exists():
        if sha256(BACKUP).lower() != EXPECTED_SHA256.lower():
            raise RuntimeError(
                "Existing backup hash mismatch; refusing to continue."
            )

    original = SOURCE.read_text(encoding="utf-8")
    patched = original

    # 1. Journal schema V1 -> V2.
    patched = replace_once(
        patched,
        "    JOURNAL_SCHEMA_VERSION = 1\n",
        "    JOURNAL_SCHEMA_VERSION = 2\n",
        "Journal schema version",
    )

    # 2. Require manifest reference fields in every journal event.
    old = '''        if event.get("status") not in self.JOURNAL_STATUSES:
            raise ValueError("Invalid journal event status.")

        timestamp = event.get("timestamp")
'''
    new = '''        if event.get("status") not in self.JOURNAL_STATUSES:
            raise ValueError("Invalid journal event status.")

        manifest_revision = event.get("manifest_revision")
        if (
            not isinstance(manifest_revision, int)
            or isinstance(manifest_revision, bool)
            or manifest_revision < 1
        ):
            raise ValueError("Invalid journal manifest revision.")

        manifest_sha256 = event.get("manifest_sha256")
        if (
            not isinstance(manifest_sha256, str)
            or not self.MANIFEST_HASH_PATTERN.fullmatch(manifest_sha256)
        ):
            raise ValueError("Invalid journal manifest SHA-256.")

        timestamp = event.get("timestamp")
'''
    patched = replace_once(
        patched, old, new, "Journal manifest reference validation"
    )

    # 3. Add historical manifest binding validator.
    anchor = '''    def _read_action_journal_unlocked(
        self,
        journal_path,
'''
    helper = '''    def _validate_journal_manifest_binding_unlocked(
        self,
        event,
        *,
        expected_sequence,
        task_id,
        owner_id,
        agent_id,
    ):
        expected_revision = expected_sequence + 1
        if event["manifest_revision"] != expected_revision:
            raise ValueError(
                "Journal manifest revision sequence is inconsistent."
            )

        manifest = self._load_manifest_revision_unlocked(
            task_id,
            event["manifest_revision"],
            owner_id=owner_id,
            agent_id=agent_id,
            expected_sha256=event["manifest_sha256"],
        )

        if manifest.get("history_schema_version") != 1:
            raise ValueError(
                "Journal events require an immutable manifest revision."
            )

        step = manifest.get("steps", {}).get(event["step_id"])
        if not isinstance(step, dict):
            raise ValueError(
                "Journal step_id is absent from its referenced manifest."
            )

        if step.get("action") != event["action"]:
            raise ValueError(
                "Journal action does not match its manifest revision."
            )

        if step.get("status") != event["status"]:
            raise ValueError(
                "Journal status does not match its manifest revision."
            )

        return manifest

    def _read_action_journal_unlocked(
        self,
        journal_path,
'''
    patched = replace_once(
        patched, anchor, helper, "Historical manifest validator insertion"
    )

    # 4. Validate the binding while reading each historical event.
    old = '''            self._validate_journal_event(
                event,
                expected_sequence=line_number,
                task_id=task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            self._validate_journal_transition(events, event)
'''
    new = '''            self._validate_journal_event(
                event,
                expected_sequence=line_number,
                task_id=task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            self._validate_journal_manifest_binding_unlocked(
                event,
                expected_sequence=line_number,
                task_id=task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            self._validate_journal_transition(events, event)
'''
    patched = replace_once(
        patched, old, new, "Journal read-time binding validation"
    )

    # 5. Make manifest revision/hash mandatory append arguments.
    old = '''    def append_action_event(
        self,
        task_id,
        step_id,
        action,
        status,
        *,
        owner_id,
        agent_id,
        details=None,
    ):
'''
    new = '''    def append_action_event(
        self,
        task_id,
        step_id,
        action,
        status,
        *,
        owner_id,
        agent_id,
        manifest_revision,
        manifest_sha256,
        details=None,
    ):
'''
    patched = replace_once(
        patched, old, new, "append_action_event signature"
    )

    # 6. Validate the supplied reference before taking the lock.
    old = '''        if status not in self.JOURNAL_STATUSES:
            raise ValueError("Unsupported journal status.")

        if details is None:
'''
    new = '''        if status not in self.JOURNAL_STATUSES:
            raise ValueError("Unsupported journal status.")

        if (
            not isinstance(manifest_revision, int)
            or isinstance(manifest_revision, bool)
            or manifest_revision < 1
        ):
            raise ValueError("A valid manifest_revision is required.")

        if (
            not isinstance(manifest_sha256, str)
            or not self.MANIFEST_HASH_PATTERN.fullmatch(manifest_sha256)
        ):
            raise ValueError("A valid manifest_sha256 is required.")

        if details is None:
'''
    patched = replace_once(
        patched, old, new, "Append argument validation"
    )

    # 7. Require the latest durable manifest and verify its exact reference.
    old = '''            events = self._read_action_journal_unlocked(
                journal_path,
                task_id,
                owner_id,
                agent_id,
            )

            event = {
'''
    new = '''            events = self._read_action_journal_unlocked(
                journal_path,
                task_id,
                owner_id,
                agent_id,
            )

            expected_revision = len(events) + 2
            if manifest_revision != expected_revision:
                raise ValueError(
                    "Manifest revision does not follow the journal sequence."
                )

            latest_manifest = self._load_task_manifest_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            if latest_manifest is None:
                raise ValueError(
                    "Manifest is missing; journal append is blocked."
                )

            if latest_manifest.get("revision") != manifest_revision:
                raise ValueError(
                    "Journal reference is not the latest manifest revision."
                )

            if latest_manifest.get("history_schema_version") != 1:
                raise ValueError(
                    "Journal append requires immutable manifest history."
                )

            latest_hash = self._manifest_fingerprint(latest_manifest)
            if latest_hash != manifest_sha256:
                raise ValueError(
                    "Latest manifest SHA-256 does not match journal reference."
                )

            event_binding = {
                "manifest_revision": manifest_revision,
                "manifest_sha256": manifest_sha256,
                "step_id": step_id.strip(),
                "action": action.strip(),
                "status": status,
            }

            self._validate_journal_manifest_binding_unlocked(
                event_binding,
                expected_sequence=len(events) + 1,
                task_id=task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            event = {
'''
    patched = replace_once(
        patched, old, new, "Append-time manifest verification"
    )

    # 8. Store the binding inside the journal record.
    old = '''                "action": action.strip(),
                "status": status,
                "timestamp": datetime.now(
'''
    new = '''                "action": action.strip(),
                "status": status,
                "manifest_revision": manifest_revision,
                "manifest_sha256": manifest_sha256,
                "timestamp": datetime.now(
'''
    patched = replace_once(
        patched, old, new, "Journal event manifest fields"
    )

    # 9. Validate latest-manifest continuity when loading a journal.
    old = '''        with self._task_lock(checkpoint_path):
            return self._read_action_journal_unlocked(
                journal_path,
                task_id,
                owner_id,
                agent_id,
            )

    def append_action_event(
'''
    new = '''        with self._task_lock(checkpoint_path):
            events = self._read_action_journal_unlocked(
                journal_path,
                task_id,
                owner_id,
                agent_id,
            )

            latest_manifest = self._load_task_manifest_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=agent_id,
            )

            if events:
                if latest_manifest is None:
                    raise ValueError(
                        "Journal exists but its latest manifest is missing."
                    )
                expected_latest_revision = events[-1]["manifest_revision"]
                if latest_manifest.get("revision") != expected_latest_revision:
                    raise ValueError(
                        "Latest manifest and journal are out of sync. "
                        "Fail-closed reconciliation is required."
                    )
            elif latest_manifest is not None:
                if latest_manifest.get("revision") != 1:
                    raise ValueError(
                        "Manifest has an unjournaled revision. "
                        "Fail-closed reconciliation is required."
                    )

            return events

    def append_action_event(
'''
    patched = replace_once(
        patched, old, new, "Journal latest-manifest consistency"
    )

    # Ensure every expected replacement produced a change.
    if patched == original:
        raise RuntimeError("Patch produced no changes.")

    if not BACKUP.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE, BACKUP)

    if sha256(BACKUP).lower() != EXPECTED_SHA256.lower():
        raise RuntimeError("Pre-patch backup hash verification failed.")

    staged_path = None
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=".checkpoint_manager_phase2_",
            suffix=".py",
            dir=str(SOURCE.parent),
        )
        staged_path = Path(temp_name)

        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
            file.write(patched)
            file.flush()
            os.fsync(file.fileno())

        py_compile.compile(
            str(staged_path),
            doraise=True,
        )

        # Confirm the original source has not changed during staging.
        if sha256(SOURCE).lower() != EXPECTED_SHA256.lower():
            raise RuntimeError(
                "Source changed during patch staging. No replacement made."
            )

        os.replace(staged_path, SOURCE)
        staged_path = None

    finally:
        if staged_path is not None and staged_path.exists():
            staged_path.unlink()

    print("PHASE 2 CHECKPOINT MANAGER PATCH APPLIED")
    print("Pre-patch backup:", BACKUP)
    print("Backup SHA256:", sha256(BACKUP))
    print("Updated source SHA256:", sha256(SOURCE))
    print("Staged Python compilation: PASS")
    print("Checkpoint schema: unchanged (V3)")
    print("Manifest schema: unchanged (V1)")
    print("Journal schema: V2")
    print("Production checkpoints: NOT TOUCHED")
    print("Model training: NOT STARTED")


if __name__ == "__main__":
    main()





