
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_HASH = "07A8C7F34C9807CF22BBA52D5B778B83911652A0868A71D05C360D0BEA18BCCB"

ROOT = Path(r"C:\Users\Lenovo\OneDrive\Documents\Projects\Personal-AI")
SOURCE = ROOT / "agent" / "checkpoint_manager.py"
BASELINE = ROOT / "backups" / "Safety-Correction-V1.1-Baseline" / "checkpoint_manager.py"
BACKUP = ROOT / "backups" / "Safety-Correction-V1.1-Phase1-PrePatch" / "checkpoint_manager.py"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def replace_method(source, name, replacement):
    marker = f"    def {name}("
    start = source.find(marker)
    if start < 0:
        raise RuntimeError(f"Method not found: {name}")

    end = source.find("\n    def ", start + len(marker))
    if end < 0:
        raise RuntimeError(f"Method boundary missing: {name}")

    return source[:start] + replacement.rstrip() + "\n" + source[end:]


def main():
    if not SOURCE.is_file() or not BASELINE.is_file():
        raise FileNotFoundError("Source or baseline backup is missing.")

    if sha256(SOURCE) != EXPECTED_HASH:
        raise RuntimeError("Source hash mismatch. No changes made.")

    if sha256(BASELINE) != EXPECTED_HASH:
        raise RuntimeError("Baseline hash mismatch. No changes made.")

    source = SOURCE.read_text(encoding="utf-8")

    anchor = "    def _manifest_fingerprint(self, manifest):"
    if source.count(anchor) != 1:
        raise RuntimeError("Manifest insertion anchor mismatch.")

    helpers = '''    def _manifest_revision_path(
        self, task_id, owner_id, agent_id, revision
    ):
        if (
            not isinstance(revision, int)
            or isinstance(revision, bool)
            or revision < 1
        ):
            raise ValueError("Invalid manifest revision.")

        checkpoint_path = self._path(task_id, owner_id, agent_id)
        return checkpoint_path.with_name(
            f"{task_id}.manifest.rev{revision:06d}.json"
        )

    def _persist_manifest_json_unlocked(
        self, path, manifest, *, immutable
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            manifest, indent=4, ensure_ascii=False
        ).encode("utf-8")

        if immutable and path.exists():
            if path.read_bytes() != payload:
                raise ValueError("Immutable revision content conflict.")
            return

        fd, temp_name = tempfile.mkstemp(
            prefix=f".{path.name}_",
            suffix=".tmp",
            dir=str(path.parent),
        )
        temp_path = Path(temp_name)

        try:
            with os.fdopen(fd, "wb") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())

            if immutable:
                try:
                    os.link(temp_path, path)
                except FileExistsError:
                    if path.read_bytes() != payload:
                        raise ValueError("Immutable revision conflict.")
            else:
                temp_path.replace(path)
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    def _load_manifest_revision_unlocked(
        self,
        task_id,
        revision,
        *,
        owner_id,
        agent_id,
        expected_sha256=None,
    ):
        path = self._manifest_revision_path(
            task_id, owner_id, agent_id, revision
        )

        if not path.is_file():
            raise ValueError(
                f"Manifest revision {revision} is missing."
            )

        try:
            with path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Historical manifest is corrupt.") from exc

        valid, reason = self.validate_manifest(
            manifest,
            expected_task_id=task_id,
            owner_id=owner_id,
            agent_id=agent_id,
        )

        if not valid:
            raise ValueError(
                "Historical manifest validation failed: " + str(reason)
            )

        if manifest.get("revision") != revision:
            raise ValueError("Historical revision mismatch.")

        # Legacy V1 snapshots have no history marker.
        if manifest.get("history_schema_version") not in (None, 1):
            raise ValueError("Unsupported manifest history version.")

        if expected_sha256 is not None:
            if (
                not isinstance(expected_sha256, str)
                or not self.MANIFEST_HASH_PATTERN.fullmatch(expected_sha256)
            ):
                raise ValueError("Invalid expected SHA-256.")

            if self._manifest_fingerprint(manifest) != expected_sha256:
                raise ValueError("Historical manifest SHA-256 mismatch.")

        return manifest

'''

    source = source.replace(anchor, helpers + anchor, 1)

    load_method = '''    def _load_task_manifest_unlocked(
        self, task_id, *, owner_id, agent_id
    ):
        path = self._manifest_path(task_id, owner_id, agent_id)

        if not path.exists():
            return None

        try:
            with path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "Manifest corrupt or unreadable. Fail-closed recovery required."
            ) from exc

        valid, reason = self.validate_manifest(
            manifest,
            expected_task_id=task_id,
            owner_id=owner_id,
            agent_id=agent_id,
        )

        if not valid:
            raise ValueError("Manifest validation failed: " + str(reason))

        history_version = manifest.get("history_schema_version")

        # Keep existing legacy manifest readable until its next save.
        if history_version is None:
            return manifest

        if history_version != 1:
            raise ValueError("Unsupported manifest history schema.")

        snapshot = self._load_manifest_revision_unlocked(
            task_id,
            manifest["revision"],
            owner_id=owner_id,
            agent_id=agent_id,
            expected_sha256=self._manifest_fingerprint(manifest),
        )

        if snapshot != manifest:
            raise ValueError(
                "Latest manifest differs from immutable revision."
            )

        return manifest
'''

    source = replace_method(
        source, "_load_task_manifest_unlocked", load_method
    )

    save_method = '''    def save_task_manifest(
        self,
        task_id,
        plan_fingerprint,
        steps,
        *,
        owner_id,
        agent_id,
        expected_revision,
    ):
        if (
            not isinstance(expected_revision, int)
            or isinstance(expected_revision, bool)
            or expected_revision < 0
        ):
            raise ValueError(
                "expected_revision must be a non-negative integer."
            )

        normalized_agent_id = self._require_identity(
            owner_id, agent_id
        )

        if (
            not isinstance(plan_fingerprint, str)
            or not self.MANIFEST_HASH_PATTERN.fullmatch(plan_fingerprint)
        ):
            raise ValueError("Invalid plan fingerprint.")

        if not isinstance(steps, dict):
            raise ValueError("Manifest steps must be a dictionary.")

        if not self._is_json_serializable(steps):
            raise ValueError("Manifest steps contain non-JSON data.")

        checkpoint_path = self._path(
            task_id, owner_id, normalized_agent_id
        )
        manifest_path = self._manifest_path(
            task_id, owner_id, normalized_agent_id
        )

        with self._task_lock(checkpoint_path):
            existing = self._load_task_manifest_unlocked(
                task_id,
                owner_id=owner_id,
                agent_id=normalized_agent_id,
            )

            current_revision = (
                existing["revision"] if existing is not None else 0
            )

            if current_revision != expected_revision:
                raise RuntimeError(
                    "Manifest revision conflict: expected "
                    f"{expected_revision}, found {current_revision}."
                )

            # Preserve the old legacy revision exactly as stored.
            if (
                existing is not None
                and existing.get("history_schema_version") is None
            ):
                legacy_path = self._manifest_revision_path(
                    task_id,
                    owner_id,
                    normalized_agent_id,
                    current_revision,
                )
                self._persist_manifest_json_unlocked(
                    legacy_path, existing, immutable=True
                )

            manifest = {
                "schema_version": self.MANIFEST_SCHEMA_VERSION,
                "history_schema_version": 1,
                "task_id": task_id,
                "owner_id": owner_id,
                "agent_id": normalized_agent_id,
                "revision": current_revision + 1,
                "plan_fingerprint": plan_fingerprint,
                "steps": steps,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }

            valid, reason = self.validate_manifest(
                manifest,
                expected_task_id=task_id,
                owner_id=owner_id,
                agent_id=normalized_agent_id,
            )

            if not valid:
                raise ValueError(str(reason))

            revision_path = self._manifest_revision_path(
                task_id,
                owner_id,
                normalized_agent_id,
                manifest["revision"],
            )

            # Immutable revision first; latest manifest second.
            self._persist_manifest_json_unlocked(
                revision_path, manifest, immutable=True
            )

            self._persist_manifest_json_unlocked(
                manifest_path, manifest, immutable=False
            )

            return manifest
'''

    source = replace_method(source, "save_task_manifest", save_method)

    # Compile before modifying the actual source file.
    compile(source, str(SOURCE), "exec")

    # Preserve a verified pre-patch backup.
    if BACKUP.exists():
        if sha256(BACKUP) != EXPECTED_HASH:
            raise RuntimeError("Existing pre-patch backup hash mismatch.")
    else:
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE, BACKUP)

        if sha256(BACKUP) != EXPECTED_HASH:
            raise RuntimeError("Pre-patch backup verification failed.")

    fd, temp_name = tempfile.mkstemp(
        prefix=".checkpoint_manager_phase1_",
        suffix=".tmp",
        dir=str(SOURCE.parent),
    )
    temp_path = Path(temp_name)

    try:
        with os.fdopen(
            fd, "w", encoding="utf-8", newline=""
        ) as file:
            file.write(source)
            file.flush()
            os.fsync(file.fileno())

        compile(temp_path.read_text(encoding="utf-8"), str(SOURCE), "exec")
        temp_path.replace(SOURCE)

    finally:
        if temp_path.exists():
            temp_path.unlink()

    print("PHASE 1 PATCH APPLIED")
    print("Backup:", BACKUP)
    print("Backup SHA256:", sha256(BACKUP))
    print("Updated source SHA256:", sha256(SOURCE))
    print("Python syntax: PASS")
    print("Checkpoint Schema V3: unchanged")
    print("Journal format: unchanged")
    print("Model training: NOT STARTED")


if __name__ == "__main__":
    main()
