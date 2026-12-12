import hashlib
import hmac
import json
import os
import stat
import uuid
from pathlib import Path
from web.conversation_store import get_connection, utc_now

from orchestrator.change_set_manager import ChangeSetManager
from orchestrator import self_development_approval


class SelfDevelopmentBackupManager:
    """
    Phase 2D: Verified backups and rollback preparation.

    This component:
    - Requires a valid, independently verified change-set.
    - Requires an approved owner-bound approval.
    - Binds the backup to the approval and change-set fingerprint.
    - Preserves original file bytes.
    - Records files that were originally absent.
    - Verifies backup contents and manifest integrity.
    - Prepares rollback eligibility checks.

    This component NEVER:
    - Modifies or deletes project source files.
    - Executes proposed code.
    - Restores files automatically.
    - Consumes the single-use approval.
    - Runs model training.
    """

    BACKUP_DIRECTORY = Path("backups") / "self_development"
    MANIFEST_NAME = "backup_manifest.json"
    MAX_MANIFEST_BYTES = 2_000_000
    MAX_BACKUP_FILE_BYTES = 1_000_000

    def __init__(self, project_root=None, change_set_manager=None):
        if change_set_manager is not None:
            self.change_set_manager = change_set_manager
            self.project_root = change_set_manager.project_root
        else:
            self.change_set_manager = ChangeSetManager(project_root)
            self.project_root = self.change_set_manager.project_root

        if not self.project_root.is_dir():
            raise ValueError("Personal-AI project root does not exist.")

    @staticmethod
    def _sha256(data):
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _reject_duplicate_json_keys(pairs):
        """Reject duplicate keys in every JSON object."""
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON manifest key: {key}")
            result[key] = value
        return result

    @staticmethod
    def _same_file_snapshot(first, second):
        """Compare regular-file identity and metadata snapshots."""
        return (
            __import__("stat").S_ISREG(first.st_mode)
            and __import__("stat").S_ISREG(second.st_mode)
            and first.st_dev == second.st_dev
            and first.st_ino == second.st_ino
            and first.st_size == second.st_size
            and first.st_mtime_ns == second.st_mtime_ns
        )

    def _read_backup_file(self, backup_path, expected_size):
        """
        Read a bounded regular backup file while checking file identity.

        Rejects symlinks and non-regular files, uses O_NOFOLLOW where
        available, and verifies descriptor and path snapshots around
        the bounded read.
        """
        if (
            type(expected_size) is not int
            or expected_size < 0
            or expected_size > self.MAX_BACKUP_FILE_BYTES
        ):
            raise ValueError("Invalid or excessive expected backup size.")

        try:
            before = backup_path.lstat()
        except OSError as error:
            raise ValueError(
                f"Cannot inspect backup file safely: {error}"
            ) from error

        if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
            raise PermissionError(
                "Backup files must be regular files, not symbolic links."
            )

        if before.st_size > self.MAX_BACKUP_FILE_BYTES:
            raise ValueError("Backup file exceeds the size limit.")

        if before.st_size != expected_size:
            raise ValueError("Backup file size does not match the manifest.")

        flags = os.O_RDONLY
        flags |= getattr(os, "O_BINARY", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)

        try:
            descriptor = os.open(str(backup_path), flags)
        except OSError as error:
            raise ValueError(
                f"Cannot safely open backup file: {error}"
            ) from error

        try:
            opened = os.fstat(descriptor)

            if not self._same_file_snapshot(before, opened):
                raise ValueError("Backup file changed while opening.")

            if opened.st_size > self.MAX_BACKUP_FILE_BYTES:
                raise ValueError("Backup file exceeds the size limit.")

            if opened.st_size != expected_size:
                raise ValueError("Opened backup size does not match manifest.")

            chunks = []
            total = 0
            read_limit = min(
                self.MAX_BACKUP_FILE_BYTES,
                expected_size,
            ) + 1

            while total < read_limit:
                remaining = read_limit - total
                chunk = os.read(descriptor, min(65536, remaining))

                if not chunk:
                    break

                chunks.append(chunk)
                total += len(chunk)

            if total > self.MAX_BACKUP_FILE_BYTES:
                raise ValueError("Backup file exceeds the size limit.")

            if total != expected_size:
                raise ValueError("Backup file changed or was truncated.")

            after = os.fstat(descriptor)

            if not self._same_file_snapshot(opened, after):
                raise ValueError("Backup file changed while being read.")

            if total != after.st_size:
                raise ValueError("Backup file read length mismatch.")

            data = b"".join(chunks)

        except OSError as error:
            raise ValueError(
                f"Cannot safely read backup file: {error}"
            ) from error
        finally:
            os.close(descriptor)

        try:
            after_path = backup_path.lstat()
        except OSError as error:
            raise ValueError(
                f"Backup file path changed during reading: {error}"
            ) from error

        if not self._same_file_snapshot(opened, after_path):
            raise ValueError("Backup file path changed during reading.")

        if len(data) != expected_size:
            raise ValueError("Backup file byte count mismatch.")

        return data

    @staticmethod
    def _is_valid_sha256(value):
        """Accept only a 64-character hexadecimal SHA-256 digest."""
        return (
            type(value) is str
            and len(value) == 64
            and all(character in "0123456789abcdef" for character in value)
        )

    @classmethod
    def _validate_manifest_types(cls, manifest):
        """Validate exact types and field semantics for schema version 1."""

        def require_integer(value, field):
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid non-negative integer: {field}")

        def require_hash(value, field):
            if not cls._is_valid_sha256(value):
                raise ValueError(f"Invalid SHA-256 field: {field}")

        if type(manifest["schema_version"]) is not int:
            raise ValueError("Invalid schema version type.")
        if manifest["schema_version"] != 1:
            raise ValueError("Unsupported backup manifest version.")

        if type(manifest["backup_status"]) is not str:
            raise ValueError("Invalid backup status type.")
        if manifest["backup_status"] != "verified":
            raise ValueError("Backup is not marked verified.")

        if type(manifest["approval_id"]) is not str:
            raise ValueError("Invalid approval ID type.")

        if type(manifest["user_id"]) is not int or manifest["user_id"] <= 0:
            raise ValueError("Invalid manifest user ID type or value.")

        require_hash(
            manifest["change_set_sha256"],
            "change_set_sha256",
        )

        require_integer(manifest["file_count"], "file_count")
        if manifest["file_count"] < 1:
            raise ValueError("Backup must contain at least one entry.")

        for field in (
            "source_files_modified",
            "automatic_rollback_performed",
            "training_performed",
        ):
            if type(manifest[field]) is not bool or manifest[field] is not False:
                raise ValueError(f"Invalid backup state flag: {field}")

        entries = manifest["entries"]
        if type(entries) is not list or not entries:
            raise ValueError("Invalid backup entries list.")

        if len(entries) != manifest["file_count"]:
            raise ValueError("Backup file count mismatch.")

        required_entry_fields = {
            "path",
            "operation",
            "originally_absent",
            "original_sha256",
            "original_size_bytes",
            "backup_file",
            "backup_sha256",
            "backup_size_bytes",
            "proposed_sha256",
            "proposed_size_bytes",
        }

        # Validate every entry's exact schema before accessing any field.
        for index, entry in enumerate(entries):
            if type(entry) is not dict or set(entry) != required_entry_fields:
                raise ValueError(f"Invalid backup entry structure: entries[{index}]")

        for index, entry in enumerate(entries):
            prefix = f"entries[{index}]"

            if type(entry["path"]) is not str or not entry["path"]:
                raise ValueError(f"Invalid entry path: {prefix}")

            if type(entry["operation"]) is not str:
                raise ValueError(f"Invalid operation type: {prefix}")

            if entry["operation"] not in {"create", "modify"}:
                raise ValueError(f"Invalid operation: {prefix}")

            if type(entry["originally_absent"]) is not bool:
                raise ValueError(f"Invalid absence flag: {prefix}")

            for field in (
                "original_size_bytes",
                "backup_size_bytes",
                "proposed_size_bytes",
            ):
                require_integer(entry[field], f"{prefix}.{field}")

            require_hash(
                entry["proposed_sha256"],
                f"{prefix}.proposed_sha256",
            )

            if entry["operation"] == "create":
                if entry["originally_absent"] is not True:
                    raise ValueError("Create entry must be originally absent.")
                if entry["original_sha256"] is not None:
                    raise ValueError("Create entry cannot have an original hash.")
                if entry["original_size_bytes"] != 0:
                    raise ValueError("Create entry original size must be zero.")
                if entry["backup_file"] is not None:
                    raise ValueError("Create entry cannot have a backup file.")
                if entry["backup_sha256"] is not None:
                    raise ValueError("Create entry cannot have a backup hash.")
                if entry["backup_size_bytes"] != 0:
                    raise ValueError("Create entry backup size must be zero.")

            else:
                if entry["originally_absent"] is not False:
                    raise ValueError("Modify entry cannot be originally absent.")

                require_hash(
                    entry["original_sha256"],
                    f"{prefix}.original_sha256",
                )
                require_hash(
                    entry["backup_sha256"],
                    f"{prefix}.backup_sha256",
                )

                backup_file = entry["backup_file"]
                if type(backup_file) is not str or not backup_file:
                    raise ValueError("Modify entry requires a backup filename.")

                if (
                    Path(backup_file).name != backup_file
                    or "/" in backup_file
                    or "\\" in backup_file
                ):
                    raise ValueError("Unsafe backup filename.")

                if entry["original_size_bytes"] != entry["backup_size_bytes"]:
                    raise ValueError("Original and backup sizes do not match.")

    def _init_integrity_table(self):
        """Create the independent SQLite backup-integrity record table."""

        with get_connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS self_development_backup_records (
                    approval_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    change_set_fingerprint TEXT NOT NULL
                        CHECK (length(change_set_fingerprint) = 64),
                    manifest_sha256 TEXT NOT NULL
                        CHECK (length(manifest_sha256) = 64),
                    backup_directory TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    verification_status TEXT NOT NULL
                        CHECK (verification_status IN ('pending', 'verified')),
                    FOREIGN KEY (approval_id)
                        REFERENCES self_development_approvals(approval_id)
                        ON DELETE CASCADE
                )
            """)

    def _record_integrity_anchor(
        self,
        user_id,
        approval_id,
        fingerprint,
        manifest_bytes,
        backup_directory,
    ):
        """Store the manifest digest independently in SQLite."""

        self._init_integrity_table()

        manifest_hash = self._sha256(manifest_bytes)
        relative_directory = str(
            backup_directory.relative_to(self.project_root)
        )

        with get_connection() as connection:
            connection.execute("""
                INSERT INTO self_development_backup_records (
                    approval_id,
                    user_id,
                    change_set_fingerprint,
                    manifest_sha256,
                    backup_directory,
                    created_at,
                    verification_status
                )
                VALUES (?, ?, ?, ?, ?, ?, 'pending')
            """, (
                approval_id,
                user_id,
                fingerprint,
                manifest_hash,
                relative_directory,
                utc_now(),
            ))

    def _mark_integrity_verified(self, user_id, approval_id):
        """Promote a pending integrity record after complete verification."""

        with get_connection() as connection:
            cursor = connection.execute("""
                UPDATE self_development_backup_records
                SET verification_status = 'verified'
                WHERE approval_id = ?
                  AND user_id = ?
                  AND verification_status = 'pending'
            """, (approval_id, user_id))

            if cursor.rowcount != 1:
                raise ValueError(
                    "Integrity record could not be promoted to verified."
                )

    def _verify_integrity_anchor(
        self,
        user_id,
        approval_id,
        fingerprint,
        manifest_bytes,
        backup_directory,
        allow_pending=False,
    ):
        """Require an independently stored matching manifest digest."""

        self._init_integrity_table()

        with get_connection() as connection:
            record = connection.execute("""
                SELECT user_id, change_set_fingerprint,
                       manifest_sha256, backup_directory,
                       verification_status
                FROM self_development_backup_records
                WHERE approval_id = ?
            """, (approval_id,)).fetchone()

        if record is None:
            raise ValueError("Independent backup integrity record is missing.")

        expected_directory = str(
            backup_directory.relative_to(self.project_root)
        )
        actual_manifest_hash = self._sha256(manifest_bytes)

        if record["user_id"] != user_id:
            raise PermissionError("Backup integrity owner mismatch.")

        if not hmac.compare_digest(
            record["change_set_fingerprint"], fingerprint
        ):
            raise ValueError("Backup integrity fingerprint mismatch.")

        if not hmac.compare_digest(
            record["manifest_sha256"], actual_manifest_hash
        ):
            raise ValueError("Backup manifest integrity anchor mismatch.")

        if record["backup_directory"] != expected_directory:
            raise ValueError("Backup directory integrity mismatch.")

        allowed_status = (
            {"pending", "verified"} if allow_pending else {"verified"}
        )
        if record["verification_status"] not in allowed_status:
            raise ValueError("Backup integrity record is not verified.")

    @staticmethod
    def _validate_approval_id(approval_id):
        try:
            parsed = uuid.UUID(approval_id)
        except (ValueError, TypeError, AttributeError):
            raise ValueError("A valid approval UUID is required.")

        if str(parsed) != approval_id.lower():
            raise ValueError("Approval ID must use canonical UUID format.")

        return str(parsed)

    def _safe_backup_directory(self, approval_id):
        base = self.project_root / self.BACKUP_DIRECTORY

        for directory in (
            self.project_root / "backups",
            base,
        ):
            if directory.exists() and directory.is_symlink():
                raise PermissionError("Backup directory cannot be a symlink.")

            if directory.exists() and not directory.is_dir():
                raise PermissionError("Backup path must be a directory.")

        base.mkdir(parents=True, exist_ok=True)

        if base.is_symlink():
            raise PermissionError("Backup directory cannot be a symlink.")

        resolved_base = base.resolve()
        try:
            resolved_base.relative_to(self.project_root)
        except ValueError:
            raise PermissionError("Backup directory is outside the project.")

        destination = base / approval_id

        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                "A backup already exists for this approval. "
                "Existing backups will never be overwritten."
            )

        return base, destination

    def _read_manifest(self, backup_directory):
        """Read a bounded regular manifest and reject duplicate JSON keys."""
        import stat

        manifest_path = backup_directory / self.MANIFEST_NAME

        try:
            before = manifest_path.lstat()
        except FileNotFoundError as error:
            raise ValueError("Backup manifest is missing.") from error

        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Backup manifest must be a regular file.")

        if before.st_size > self.MAX_MANIFEST_BYTES:
            raise ValueError("Backup manifest exceeds the size limit.")

        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(manifest_path, flags)

        with os.fdopen(descriptor, "rb") as handle:
            opened = os.fstat(handle.fileno())

            if not self._same_file_snapshot(before, opened):
                raise ValueError("Backup manifest changed while opening.")

            raw = handle.read(self.MAX_MANIFEST_BYTES + 1)

            if len(raw) > self.MAX_MANIFEST_BYTES:
                raise ValueError("Backup manifest exceeds the size limit.")

            after_read = os.fstat(handle.fileno())
            if not self._same_file_snapshot(opened, after_read):
                raise ValueError("Backup manifest changed while reading.")

        after_path = manifest_path.lstat()
        if not self._same_file_snapshot(opened, after_path):
            raise ValueError("Backup manifest path changed during reading.")

        try:
            manifest = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=self._reject_duplicate_json_keys,
            )
        except (UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("Backup manifest is invalid.") from error

        return manifest, raw

    def _verify_approved_owner(
        self,
        user_id,
        approval_id,
        fingerprint,
        *,
        allowed_statuses=("approved",),
    ):
        record = self_development_approval.get_approval(
            user_id,
            approval_id,
        )

        if record is None:
            raise PermissionError(
                "Approval does not exist or does not belong to this owner."
            )

        if record["status"] not in allowed_statuses:
            raise PermissionError(
                "A currently approved change-set is required."
            )

        if not hmac.compare_digest(
            record["change_set_fingerprint"],
            fingerprint,
        ):
            raise PermissionError(
                "Approval fingerprint does not match the change-set."
            )

    def create_verified_backup(
        self,
        user_id,
        approval_id,
        change_set,
    ):
        """
        Create a verified backup for an approved change-set.

        No project source file is modified. Approval remains approved
        for the future single-use Writer stage.
        """

        approval_id = self._validate_approval_id(approval_id)

        if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
            raise ValueError("A valid authenticated user ID is required.")

        verification = self.change_set_manager.verify_change_set(
            change_set
        )

        if (
            not isinstance(verification, dict)
            or verification.get("status") != "verified"
            or verification.get("verified") is not True
        ):
            raise ValueError(
                "Change-set verification failed. Backup was not created."
            )

        fingerprint = verification.get("change_set_sha256")

        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
        ):
            raise ValueError("Invalid verified change-set fingerprint.")

        self._verify_approved_owner(
            user_id,
            approval_id,
            fingerprint,
        )

        base, destination = self._safe_backup_directory(approval_id)

        # Exclusive directory creation prevents accidental reuse.
        destination.mkdir(exist_ok=False)

        entries = []
        created_backup_files = []

        try:
            for index, entry in enumerate(
                change_set["changes"],
                start=1,
            ):
                normalized, target = (
                    self.change_set_manager._safe_target(entry["path"])
                )

                original_bytes, _ = (
                    self.change_set_manager._read_original(target)
                )

                current_hash = (
                    self._sha256(original_bytes)
                    if original_bytes is not None
                    else None
                )

                if current_hash != entry["original_sha256"]:
                    raise ValueError(
                        f"Original file changed before backup: {normalized}"
                    )

                if (
                    original_bytes is not None
                    and len(original_bytes) != entry["original_size_bytes"]
                ):
                    raise ValueError(
                        f"Original file size changed: {normalized}"
                    )

                if entry["operation"] == "create":
                    backup_name = None
                    backup_hash = None
                    backup_size = 0
                    originally_absent = True

                elif entry["operation"] == "modify":
                    if original_bytes is None:
                        raise ValueError(
                            f"Original file disappeared: {normalized}"
                        )

                    backup_name = f"{index:03d}_{self._sha256(normalized.encode('utf-8'))[:16]}.bin"
                    backup_path = destination / backup_name

                    with backup_path.open("xb") as handle:
                        handle.write(original_bytes)
                        handle.flush()
                        os.fsync(handle.fileno())

                    created_backup_files.append(backup_path)

                    # Read back through the bounded secure reader.
                    stored_bytes = self._read_backup_file(
                        backup_path,
                        len(original_bytes),
                    )
                    backup_hash = self._sha256(stored_bytes)
                    original_hash = self._sha256(original_bytes)

                    if (
                        backup_hash != original_hash
                        or stored_bytes != original_bytes
                    ):
                        raise ValueError(
                            f"Backup verification failed: {normalized}"
                        )

                    backup_size = len(stored_bytes)
                    originally_absent = False

                else:
                    raise ValueError(
                        f"Unsupported change operation: {normalized}"
                    )

                entries.append({
                    "path": normalized,
                    "operation": entry["operation"],
                    "originally_absent": originally_absent,
                    "original_sha256": entry["original_sha256"],
                    "original_size_bytes": entry["original_size_bytes"],
                    "backup_file": backup_name,
                    "backup_sha256": backup_hash,
                    "backup_size_bytes": backup_size,
                    "proposed_sha256": entry["proposed_sha256"],
                    "proposed_size_bytes": entry["proposed_size_bytes"],
                })

            manifest = {
                "schema_version": 1,
                "backup_status": "verified",
                "approval_id": approval_id,
                "user_id": user_id,
                "change_set_sha256": fingerprint,
                "file_count": len(entries),
                "entries": entries,
                "source_files_modified": False,
                "automatic_rollback_performed": False,
                "training_performed": False,
            }

            manifest_bytes = json.dumps(
                manifest,
                sort_keys=True,
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8")

            if len(manifest_bytes) > self.MAX_MANIFEST_BYTES:
                raise ValueError("Backup manifest exceeds the size limit.")

            manifest_path = destination / self.MANIFEST_NAME

            with manifest_path.open("xb") as handle:
                handle.write(manifest_bytes)
                handle.flush()
                os.fsync(handle.fileno())

            # Anchor the exact manifest bytes in the independent SQLite DB.
            self._record_integrity_anchor(
                user_id,
                approval_id,
                fingerprint,
                manifest_bytes,
                destination,
            )

            # Verify the complete backup through the public verification path.
            verification_result = self.verify_backup(
                user_id,
                approval_id,
                expected_fingerprint=fingerprint,
                _allow_pending=True,
            )

            if verification_result["verified"] is not True:
                raise ValueError("Initial backup verification failed.")

            self._mark_integrity_verified(user_id, approval_id)

            verification_result = self.verify_backup(
                user_id,
                approval_id,
                expected_fingerprint=fingerprint,
            )

            if verification_result["verified"] is not True:
                raise ValueError("Final backup verification failed.")

            return {
                "status": "backup_verified",
                "approval_id": approval_id,
                "change_set_sha256": fingerprint,
                "backup_directory": str(destination.relative_to(self.project_root)),
                "file_count": len(entries),
                "verified": True,
                "source_files_modified": False,
                "approval_consumed": False,
                "training_performed": False,
            }

        except Exception:
            # Keep any partial backup for inspection; never touch source files.
            raise

    def verify_backup(
        self,
        user_id,
        approval_id,
        expected_fingerprint=None,
        *,
        _allow_pending=False,
        allow_consumed=False,
    ):
        """Verify the backup manifest and every stored original file."""

        approval_id = self._validate_approval_id(approval_id)

        if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
            raise ValueError("A valid authenticated user ID is required.")

        base = self.project_root / self.BACKUP_DIRECTORY
        backup_directory = base / approval_id

        if (
            base.is_symlink()
            or backup_directory.is_symlink()
            or not backup_directory.is_dir()
        ):
            raise ValueError("Backup directory is missing or unsafe.")

        try:
            backup_directory.resolve().relative_to(self.project_root)
        except ValueError:
            raise PermissionError("Backup directory is outside the project.")

        manifest, manifest_bytes = self._read_manifest(backup_directory)

        expected_fields = {
            "schema_version",
            "backup_status",
            "approval_id",
            "user_id",
            "change_set_sha256",
            "file_count",
            "entries",
            "source_files_modified",
            "automatic_rollback_performed",
            "training_performed",
        }

        if not isinstance(manifest, dict) or set(manifest) != expected_fields:
            raise ValueError("Invalid backup manifest structure.")

        self._validate_manifest_types(manifest)

        # Enforce unique backup names before consulting the integrity database.
        expected_directory_names = {self.MANIFEST_NAME.casefold()}
        seen_backup_names = set()

        for entry in manifest["entries"]:
            if entry["operation"] != "modify":
                continue

            backup_name = entry["backup_file"]
            folded_name = backup_name.casefold()

            if folded_name == self.MANIFEST_NAME.casefold():
                raise ValueError("Backup filename collides with the manifest.")

            if folded_name in seen_backup_names:
                raise ValueError("Duplicate backup filename.")

            seen_backup_names.add(folded_name)
            expected_directory_names.add(folded_name)

        # The directory must contain exactly the manifest and listed backups.
        actual_directory_names = set()

        for child in backup_directory.iterdir():
            folded_name = child.name.casefold()

            if folded_name in actual_directory_names:
                raise ValueError("Duplicate directory filename.")

            child_info = child.lstat()

            if not stat.S_ISREG(child_info.st_mode):
                raise ValueError(
                    "Backup directory contains a non-regular or unsafe entry."
                )

            actual_directory_names.add(folded_name)

        if actual_directory_names != expected_directory_names:
            raise ValueError(
                "Backup directory contents do not match the manifest."
            )

        self._verify_integrity_anchor(
            user_id,
            approval_id,
            manifest["change_set_sha256"],
            manifest_bytes,
            backup_directory,
            allow_pending=_allow_pending,
        )

        if manifest["schema_version"] != 1:
            raise ValueError("Unsupported backup manifest version.")

        if manifest["backup_status"] != "verified":
            raise ValueError("Backup is not marked verified.")

        if manifest["approval_id"] != approval_id:
            raise ValueError("Backup approval ID mismatch.")

        if manifest["user_id"] != user_id:
            raise PermissionError("Backup belongs to another owner.")

        fingerprint = manifest["change_set_sha256"]

        if expected_fingerprint is not None:
            if not self._is_valid_sha256(expected_fingerprint):
                raise ValueError("Invalid expected fingerprint.")

            if not hmac.compare_digest(
                fingerprint,
                expected_fingerprint,
            ):
                raise ValueError("Backup fingerprint mismatch.")

        allowed_statuses = (
            ("approved", "consumed") if allow_consumed else ("approved",)
        )
        self._verify_approved_owner(
            user_id,
            approval_id,
            fingerprint,
            allowed_statuses=allowed_statuses,
        )

        if (
            manifest["source_files_modified"] is not False
            or manifest["automatic_rollback_performed"] is not False
            or manifest["training_performed"] is not False
        ):
            raise ValueError("Unexpected backup state flags.")

        entries = manifest["entries"]

        if (
            not isinstance(entries, list)
            or not entries
            or len(entries) != manifest["file_count"]
            or len(entries) > self.change_set_manager.MAX_FILES
        ):
            raise ValueError("Invalid backup entry count.")

        seen_paths = set()
        verified_files = []

        for entry in entries:
            required = {
                "path",
                "operation",
                "originally_absent",
                "original_sha256",
                "original_size_bytes",
                "backup_file",
                "backup_sha256",
                "backup_size_bytes",
                "proposed_sha256",
                "proposed_size_bytes",
            }

            if not isinstance(entry, dict) or set(entry) != required:
                raise ValueError("Invalid backup entry.")

            normalized, _ = self.change_set_manager._safe_target(
                entry["path"]
            )

            if normalized in seen_paths:
                raise ValueError("Duplicate backup path.")

            seen_paths.add(normalized)

            if entry["operation"] not in {"create", "modify"}:
                raise ValueError("Invalid backup operation.")

            if entry["operation"] == "create":
                if (
                    entry["originally_absent"] is not True
                    or entry["original_sha256"] is not None
                    or entry["backup_file"] is not None
                    or entry["backup_sha256"] is not None
                    or entry["backup_size_bytes"] != 0
                ):
                    raise ValueError("Invalid originally-absent record.")

            else:
                if entry["originally_absent"] is not False:
                    raise ValueError("Invalid original-file record.")

                backup_name = entry["backup_file"]

                if (
                    not isinstance(backup_name, str)
                    or Path(backup_name).name != backup_name
                    or "/" in backup_name
                    or "\\" in backup_name
                ):
                    raise ValueError("Unsafe backup filename.")

                backup_path = backup_directory / backup_name

                if backup_path.is_symlink() or not backup_path.is_file():
                    raise ValueError("Backup file is missing or unsafe.")

                stored_bytes = self._read_backup_file(
                    backup_path,
                    entry["backup_size_bytes"],
                )
                stored_hash = self._sha256(stored_bytes)

                if (
                    stored_hash != entry["original_sha256"]
                    or stored_hash != entry["backup_sha256"]
                    or len(stored_bytes) != entry["original_size_bytes"]
                    or len(stored_bytes) != entry["backup_size_bytes"]
                ):
                    raise ValueError(
                        f"Backup integrity mismatch: {normalized}"
                    )

            verified_files.append(normalized)

        return {
            "status": "verified",
            "verified": True,
            "approval_id": approval_id,
            "change_set_sha256": fingerprint,
            "file_count": len(verified_files),
            "verified_files": verified_files,
            "source_files_modified": False,
            "automatic_rollback_performed": False,
        }

    def prepare_rollback(
        self,
        user_id,
        approval_id,
        expected_fingerprint=None,
    ):
        """
        Check rollback eligibility without restoring, deleting or writing
        any project source files.
        """

        backup_result = self.verify_backup(
            user_id,
            approval_id,
            expected_fingerprint,
            allow_consumed=True,
        )

        backup_directory = (
            self.project_root / self.BACKUP_DIRECTORY / approval_id
        )
        manifest, _ = self._read_manifest(backup_directory)

        checks = []

        for entry in manifest["entries"]:
            normalized, target = self.change_set_manager._safe_target(
                entry["path"]
            )

            current_bytes, _ = (
                self.change_set_manager._read_original(target)
            )

            current_hash = (
                self._sha256(current_bytes)
                if current_bytes is not None
                else None
            )

            if entry["operation"] == "modify":
                if current_hash == entry["proposed_sha256"]:
                    status = "eligible_to_restore_original"
                elif current_hash == entry["original_sha256"]:
                    status = "already_original"
                else:
                    status = "conflict"

            else:
                if current_bytes is None:
                    status = "already_absent"
                elif current_hash == entry["proposed_sha256"]:
                    status = "eligible_to_remove_created_file"
                else:
                    status = "conflict"

            checks.append({
                "path": normalized,
                "status": status,
            })

        return {
            "status": "rollback_prepared",
            "backup_verified": backup_result["verified"],
            "checks": checks,
            "all_checks_safe": all(
                item["status"] != "conflict" for item in checks
            ),
            "source_files_modified": False,
            "automatic_rollback_performed": False,
        }

    def list_backup_records(self, user_id, limit=50):
        """Return backup integrity records belonging to one authenticated owner."""

        if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
            raise ValueError("A valid authenticated user ID is required.")

        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 200:
            raise ValueError("limit must be an integer between 1 and 200.")

        self._init_integrity_table()

        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT approval_id, user_id, change_set_fingerprint,
                       manifest_sha256, backup_directory,
                       created_at, verification_status
                FROM self_development_backup_records
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()

        return [dict(row) for row in rows]