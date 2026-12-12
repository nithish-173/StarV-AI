import difflib
import os
import re
import stat
import hashlib
import hmac
import json
from pathlib import Path, PurePosixPath


class ChangeSetManager:
    """
    Phase 2B: Read-only change-set preparation and verification.

    This component:
    - Previews proposed file creation and modification.
    - Calculates original and proposed SHA256 hashes.
    - Generates deterministic change-set fingerprints.
    - Rejects protected paths and symbolic links.
    - Detects changes made after preview generation.

    This component NEVER:
    - Creates, edits, overwrites or deletes project files.
    - Executes proposed code.
    - Creates backups.
    - Approves or executes change-sets.
    """

    MAX_FILES = 100
    MAX_FILE_BYTES = 1_000_000

    ADDITIONAL_PROTECTED_PATHS = {
        "security/security_settings.json",
        "security/security_manager.py",
        "security/authorization_policy.py",
        "permissions/permissions.json",
        "permissions/permission_manager.py",
        "orchestrator/self_development_engine.py",
        "orchestrator/change_set_manager.py",
    }

    def __init__(self, project_root=None, engine=None):
        if project_root is None:
            project_root = Path(__file__).resolve().parents[1]

        self.project_root = Path(project_root).resolve()

        if not self.project_root.is_dir():
            raise ValueError("Personal-AI project root does not exist.")

        if engine is None:
            from orchestrator.self_development_engine import (
                SelfDevelopmentEngine,
            )
            engine = SelfDevelopmentEngine(self.project_root)

        self.engine = engine

    @staticmethod
    def _sha256(data):
        return hashlib.sha256(data).hexdigest()

    def _normalize_path(self, relative_path):
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError("A non-empty relative file path is required.")

        if "\x00" in relative_path:
            raise ValueError("Null bytes are not allowed in file paths.")

        normalized = relative_path.replace("\\", "/")

        path = PurePosixPath(normalized)

        if path.is_absolute() or path.anchor:
            raise PermissionError("Absolute paths are not allowed.")

        if any(part in {"", ".", ".."} for part in normalized.split("/")):
            raise PermissionError("Invalid path components.")

        if ":" in normalized:
            raise PermissionError("Drive-qualified paths are not allowed.")

        return path.as_posix()

    def _safe_target(self, relative_path):
        normalized = self._normalize_path(relative_path)

        target = self.project_root.joinpath(*normalized.split("/"))

        current = self.project_root

        for part in normalized.split("/"):
            current = current / part

            if current.is_symlink():
                raise PermissionError(
                    "Symbolic links are not allowed in change-set paths."
                )

        resolved = target.resolve(strict=False)

        try:
            resolved.relative_to(self.project_root)
        except ValueError:
            raise PermissionError(
                "Change-set path is outside Personal-AI."
            )

        if self._is_protected(normalized):
            raise PermissionError(
                f"Protected file cannot be modified: {normalized}"
            )

        if target.exists() and not target.is_file():
            raise PermissionError(
                "Change-set targets must be regular files."
            )

        return normalized, target

    def _is_protected(self, relative_path):
        normalized = relative_path.replace("\\", "/")
        normalized_key = normalized.casefold()

        additional_protected = {
            item.casefold()
            for item in self.ADDITIONAL_PROTECTED_PATHS
        }

        if normalized_key in additional_protected:
            return True

        # Apply the existing engine protection rules using a
        # case-folded path without modifying the engine itself.
        if self.engine._is_protected(normalized):
            return True

        if self.engine._is_protected(normalized_key):
            return True

        return False

    def _read_original(self, target):
        """
        Read an existing regular file without allowing unbounded reads.

        Uses O_NOFOLLOW where available and compares file metadata before
        and after opening to reduce symbolic-link and replacement risks.
        This remains a read-only operation.
        """
        try:
            before = target.lstat()
        except FileNotFoundError:
            return None, None
        except OSError as error:
            raise ValueError(
                f"Cannot inspect existing file safely: {error}"
            ) from error

        if stat.S_ISLNK(before.st_mode):
            raise PermissionError(
                "Symbolic links are not allowed in change-set paths."
            )

        if not stat.S_ISREG(before.st_mode):
            raise PermissionError(
                "Change-set targets must be regular files."
            )

        if before.st_size > self.MAX_FILE_BYTES:
            raise ValueError(
                f"Existing file exceeds size limit: {target.name}"
            )

        flags = os.O_RDONLY

        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY

        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW

        try:
            descriptor = os.open(str(target), flags)
        except OSError as error:
            raise ValueError(
                f"Cannot safely open existing file: {error}"
            ) from error

        try:
            opened = os.fstat(descriptor)

            if not stat.S_ISREG(opened.st_mode):
                raise PermissionError(
                    "Opened target is not a regular file."
                )

            if (
                before.st_dev != opened.st_dev
                or before.st_ino != opened.st_ino
            ):
                raise ValueError(
                    "File changed while it was being opened."
                )

            if opened.st_size > self.MAX_FILE_BYTES:
                raise ValueError(
                    f"Existing file exceeds size limit: {target.name}"
                )

            chunks = []
            total = 0

            while total <= self.MAX_FILE_BYTES:
                remaining = self.MAX_FILE_BYTES + 1 - total
                chunk = os.read(
                    descriptor,
                    min(65536, remaining),
                )

                if not chunk:
                    break

                chunks.append(chunk)
                total += len(chunk)

            if total > self.MAX_FILE_BYTES:
                raise ValueError(
                    f"Existing file exceeds size limit: {target.name}"
                )

            after = os.fstat(descriptor)

            if (
                opened.st_dev != after.st_dev
                or opened.st_ino != after.st_ino
                or opened.st_size != after.st_size
                or total != after.st_size
            ):
                raise ValueError(
                    "File changed while it was being read."
                )

            original_bytes = b"".join(chunks)

        except OSError as error:
            raise ValueError(
                f"Cannot safely read existing file: {error}"
            ) from error
        finally:
            os.close(descriptor)

        try:
            original_text = original_bytes.decode("utf-8")
        except UnicodeError as error:
            raise ValueError(
                f"Existing file is not valid UTF-8: {error}"
            ) from error

        return original_bytes, original_text

    def _fingerprint(self, entries):
        manifest = [
            {
                "path": entry["path"],
                "operation": entry["operation"],
                "original_sha256": entry["original_sha256"],
                "proposed_sha256": entry["proposed_sha256"],
                "original_size_bytes": entry["original_size_bytes"],
                "proposed_size_bytes": entry["proposed_size_bytes"],
                "diff": entry["diff"],
            }
            for entry in entries
        ]

        canonical = json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

        return self._sha256(canonical)

    def prepare_change_set(self, changes):
        """
        Prepare a read-only preview.

        Expected input:
        [
            {
                "path": "relative/path.py",
                "content": "proposed file contents"
            }
        ]
        """

        if not isinstance(changes, list) or not changes:
            raise ValueError("At least one proposed change is required.")

        if len(changes) > self.MAX_FILES:
            raise ValueError(
                f"A change-set cannot exceed {self.MAX_FILES} files."
            )

        entries = []
        seen_paths = set()

        for change in changes:
            if not isinstance(change, dict):
                raise ValueError("Every change must be a dictionary.")

            if set(change.keys()) != {"path", "content"}:
                raise ValueError(
                    "Each change must contain exactly path and content."
                )

            normalized, target = self._safe_target(change["path"])

            if normalized in seen_paths:
                raise ValueError(
                    f"Duplicate target path: {normalized}"
                )

            seen_paths.add(normalized)

            proposed_content = change["content"]

            if not isinstance(proposed_content, str):
                raise ValueError("Proposed file content must be text.")

            proposed_bytes = proposed_content.encode("utf-8")

            if len(proposed_bytes) > self.MAX_FILE_BYTES:
                raise ValueError(
                    f"Proposed file exceeds size limit: {normalized}"
                )

            original_bytes, original_text = self._read_original(target)

            if original_bytes is not None and original_bytes == proposed_bytes:
                raise ValueError(
                    f"No changes detected for: {normalized}"
                )

            operation = (
                "create" if original_bytes is None else "modify"
            )

            original_hash = (
                self._sha256(original_bytes)
                if original_bytes is not None
                else None
            )

            proposed_hash = self._sha256(proposed_bytes)

            before_lines = (
                original_text.splitlines(keepends=True)
                if original_text is not None
                else []
            )

            after_lines = proposed_content.splitlines(keepends=True)

            diff = "".join(
                difflib.unified_diff(
                    before_lines,
                    after_lines,
                    fromfile=f"a/{normalized}",
                    tofile=f"b/{normalized}",
                )
            )

            entries.append({
                "path": normalized,
                "operation": operation,
                "original_sha256": original_hash,
                "proposed_sha256": proposed_hash,
                "original_size_bytes": (
                    len(original_bytes)
                    if original_bytes is not None
                    else 0
                ),
                "proposed_size_bytes": len(proposed_bytes),
                "proposed_content": proposed_content,
                "diff": diff,
            })

        entries.sort(key=lambda item: item["path"])

        fingerprint = self._fingerprint(entries)

        return {
            "status": "preview_ready",
            "mode": "read_only",
            "schema_version": 1,
            "change_set_sha256": fingerprint,
            "file_count": len(entries),
            "changes": entries,
            "approval_required": True,
            "approval_granted": False,
            "changes_applied": False,
            "backup_created": False,
            "execution_performed": False,
            "training_performed": False,
        }

    def verify_change_set(self, change_set):
        """
        Verify strict preview structure, content integrity, fingerprint,
        and current original file hashes.

        This method does not modify any files.
        """

        if not isinstance(change_set, dict):
            raise ValueError("A valid change-set dictionary is required.")

        expected_top_level = {
            "status",
            "mode",
            "schema_version",
            "change_set_sha256",
            "file_count",
            "changes",
            "approval_required",
            "approval_granted",
            "changes_applied",
            "backup_created",
            "execution_performed",
            "training_performed",
        }

        if set(change_set) != expected_top_level:
            raise ValueError("Invalid change-set metadata fields.")

        if change_set["status"] != "preview_ready":
            raise ValueError("Change-set is not in preview_ready state.")

        if change_set["mode"] != "read_only":
            raise ValueError("Unsupported change-set mode.")

        if (
            type(change_set["schema_version"]) is not int
            or change_set["schema_version"] != 1
        ):
            raise ValueError("Unsupported change-set schema version.")

        expected_flags = {
            "approval_required": True,
            "approval_granted": False,
            "changes_applied": False,
            "backup_created": False,
            "execution_performed": False,
            "training_performed": False,
        }

        for field, expected in expected_flags.items():
            if type(change_set[field]) is not bool:
                raise ValueError(f"Invalid state flag: {field}")

            if change_set[field] is not expected:
                raise ValueError(f"Unexpected state flag: {field}")

        entries = change_set["changes"]

        if not isinstance(entries, list) or not entries:
            raise ValueError("Change-set entries are missing.")

        if len(entries) > self.MAX_FILES:
            raise ValueError("Change-set exceeds the file limit.")

        if (
            type(change_set["file_count"]) is not int
            or change_set["file_count"] != len(entries)
        ):
            raise ValueError("Change-set file count mismatch.")

        fingerprint = change_set["change_set_sha256"]

        if (
            not isinstance(fingerprint, str)
            or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None
        ):
            raise ValueError("Invalid change-set SHA256 format.")

        expected_entry_fields = {
            "path",
            "operation",
            "original_sha256",
            "proposed_sha256",
            "original_size_bytes",
            "proposed_size_bytes",
            "proposed_content",
            "diff",
        }

        seen_paths = set()
        current_hash_checks = []

        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Invalid change-set entry.")

            if set(entry) != expected_entry_fields:
                raise ValueError("Invalid change-set entry fields.")

            normalized, target = self._safe_target(entry["path"])

            if normalized != entry["path"]:
                raise ValueError("Change-set path is not canonical.")

            if normalized in seen_paths:
                raise ValueError("Duplicate path in change-set.")

            seen_paths.add(normalized)

            operation = entry["operation"]
            original_hash = entry["original_sha256"]
            proposed_hash = entry["proposed_sha256"]

            if operation not in {"create", "modify"}:
                raise ValueError(f"Invalid operation for: {normalized}")

            if original_hash is not None:
                if (
                    not isinstance(original_hash, str)
                    or re.fullmatch(r"[0-9a-f]{64}", original_hash) is None
                ):
                    raise ValueError(
                        f"Invalid original SHA256: {normalized}"
                    )

            if (
                not isinstance(proposed_hash, str)
                or re.fullmatch(r"[0-9a-f]{64}", proposed_hash) is None
            ):
                raise ValueError(
                    f"Invalid proposed SHA256: {normalized}"
                )

            original_size = entry["original_size_bytes"]
            proposed_size = entry["proposed_size_bytes"]

            if (
                type(original_size) is not int
                or original_size < 0
                or original_size > self.MAX_FILE_BYTES
            ):
                raise ValueError(
                    f"Invalid original file size: {normalized}"
                )

            if (
                type(proposed_size) is not int
                or proposed_size < 0
                or proposed_size > self.MAX_FILE_BYTES
            ):
                raise ValueError(
                    f"Invalid proposed file size: {normalized}"
                )

            proposed_content = entry["proposed_content"]

            if not isinstance(proposed_content, str):
                raise ValueError("Invalid proposed content.")

            proposed_bytes = proposed_content.encode("utf-8")

            if len(proposed_bytes) != proposed_size:
                raise ValueError(
                    f"Proposed size mismatch: {normalized}"
                )

            if self._sha256(proposed_bytes) != proposed_hash:
                raise ValueError(
                    f"Proposed content hash mismatch: {normalized}"
                )

            expected_operation = (
                "create" if original_hash is None else "modify"
            )

            if operation != expected_operation:
                raise ValueError(
                    f"Invalid operation for: {normalized}"
                )

            diff = entry["diff"]

            if not isinstance(diff, str):
                raise ValueError(f"Invalid diff: {normalized}")

            original_bytes, original_text = self._read_original(target)

            current_hash = (
                self._sha256(original_bytes)
                if original_bytes is not None
                else None
            )

            if current_hash == original_hash:
                actual_original_size = (
                    len(original_bytes)
                    if original_bytes is not None
                    else 0
                )

                if actual_original_size != original_size:
                    raise ValueError(
                        f"Original file size mismatch: {normalized}"
                    )

                before_lines = (
                    original_text.splitlines(keepends=True)
                    if original_text is not None
                    else []
                )

                after_lines = proposed_content.splitlines(
                    keepends=True
                )

                expected_diff = "".join(
                    difflib.unified_diff(
                        before_lines,
                        after_lines,
                        fromfile=f"a/{normalized}",
                        tofile=f"b/{normalized}",
                    )
                )

                if diff != expected_diff:
                    raise ValueError(
                        f"Change preview diff mismatch: {normalized}"
                    )

            current_hash_checks.append({
                "path": normalized,
                "status": (
                    "unchanged"
                    if current_hash == original_hash
                    else "changed_since_preview"
                ),
            })

        expected_fingerprint = self._fingerprint(entries)

        if not hmac.compare_digest(
            expected_fingerprint,
            fingerprint,
        ):
            raise ValueError("Change-set fingerprint mismatch.")

        if any(
            item["status"] != "unchanged"
            for item in current_hash_checks
        ):
            return {
                "status": "stale",
                "verified": False,
                "change_set_sha256": expected_fingerprint,
                "file_checks": current_hash_checks,
                "changes_applied": False,
            }

        return {
            "status": "verified",
            "verified": True,
            "change_set_sha256": expected_fingerprint,
            "file_checks": current_hash_checks,
            "changes_applied": False,
        }

