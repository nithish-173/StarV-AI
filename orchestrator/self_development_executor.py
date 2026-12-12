import os
import tempfile
from pathlib import Path

from orchestrator import self_development_approval
from orchestrator.change_set_manager import ChangeSetManager
from orchestrator.self_development_backup_manager import (
    SelfDevelopmentBackupManager,
)


class SelfDevelopmentExecutor:
    """
    Phase 2E: Controlled single-use change-set apply and verified rollback.

    Enforces:
    - Independent change-set verification and protected-path guards.
    - Mandatory pre-change verified backup bound to owner and fingerprint.
    - Atomic single-use approval consumption prior to touching files.
    - Atomic temporary-file writes and explicit rollback safety checks.
    - Zero execution of training or automated unapproved changes.
    """

    def __init__(
        self,
        project_root=None,
        change_set_manager=None,
        backup_manager=None,
    ):
        if backup_manager is not None:
            self.backup_manager = backup_manager
            self.change_set_manager = backup_manager.change_set_manager
            self.project_root = backup_manager.project_root
        elif change_set_manager is not None:
            self.change_set_manager = change_set_manager
            self.project_root = change_set_manager.project_root
            self.backup_manager = SelfDevelopmentBackupManager(
                project_root=self.project_root,
                change_set_manager=change_set_manager,
            )
        else:
            self.change_set_manager = ChangeSetManager(project_root)
            self.project_root = self.change_set_manager.project_root
            self.backup_manager = SelfDevelopmentBackupManager(
                project_root=self.project_root,
                change_set_manager=self.change_set_manager,
            )

    @staticmethod
    def _validate_user_id(user_id):
        if (
            not isinstance(user_id, int)
            or isinstance(user_id, bool)
            or user_id <= 0
        ):
            raise ValueError("A valid authenticated user ID is required.")

    @staticmethod
    def _write_bytes_atomic(target: Path, payload: bytes):
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=".self_dev_",
            suffix=".tmp",
            dir=str(target.parent),
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, target)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def execute_change_set(
        self,
        user_id,
        approval_id,
        change_set,
        *,
        post_apply_check=None,
    ):
        """
        Verify change-set + backup, consume approval once, and apply atomically.
        """
        self._validate_user_id(user_id)
        approval_id = self.backup_manager._validate_approval_id(approval_id)

        if not isinstance(change_set, dict):
            raise ValueError("A valid change-set dictionary is required.")
        fingerprint = change_set.get("change_set_sha256")
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise ValueError("Invalid change-set fingerprint.")

        # Fail closed on approval ownership/state before filesystem inspection.
        record = self_development_approval.get_approval(user_id, approval_id)
        if record is None or record["status"] != "approved":
            raise PermissionError(
                "A currently approved change-set owned by this user is required."
            )
        if record["change_set_fingerprint"] != fingerprint:
            raise PermissionError("Approval fingerprint mismatch.")

        verification = self.change_set_manager.verify_change_set(change_set)
        if not isinstance(verification, dict) or verification.get("verified") is not True:
            raise ValueError("Change-set verification failed.")

        # Require an already-created, independently verified backup before applying.
        backup_status = self.backup_manager.verify_backup(
            user_id,
            approval_id,
            expected_fingerprint=fingerprint,
        )
        if backup_status.get("verified") is not True:
            raise PermissionError("A verified pre-change backup is required before apply.")

        consumed = self_development_approval.consume_approval(
            user_id,
            approval_id,
            fingerprint,
        )
        if not consumed:
            raise PermissionError(
                "Approval could not be consumed (missing, wrong owner, expired, "
                "not approved, already used, or fingerprint mismatch)."
            )

        backup_dir = (
            self.project_root
            / self.backup_manager.BACKUP_DIRECTORY
            / approval_id
        )
        manifest, _ = self.backup_manager._read_manifest(backup_dir)
        manifest_by_path = {
            item["path"]: item for item in manifest["entries"]
        }

        applied_entries = []
        applied_paths = []
        try:
            for entry in change_set["changes"]:
                normalized, target = self.change_set_manager._safe_target(
                    entry["path"]
                )
                payload = entry["proposed_content"].encode("utf-8")
                self._write_bytes_atomic(target, payload)
                applied_paths.append((normalized, target))
                applied_entries.append({
                    "path": normalized,
                    "operation": entry["operation"],
                    "applied_sha256": self.change_set_manager._sha256(payload),
                })
        except Exception as write_exc:
            # Attempt best-effort compensation restore for files touched in this batch.
            for normalized, target in reversed(applied_paths):
                m_entry = manifest_by_path.get(normalized)
                if not m_entry:
                    continue
                if m_entry["operation"] == "create" and m_entry["originally_absent"]:
                    if target.exists():
                        target.unlink()
                elif m_entry["operation"] == "modify" and m_entry["backup_file"]:
                    bak_path = backup_dir / m_entry["backup_file"]
                    orig_bytes = self.backup_manager._read_backup_file(
                        bak_path,
                        m_entry["backup_size_bytes"],
                    )
                    self._write_bytes_atomic(target, orig_bytes)
            raise RuntimeError(
                f"Apply failed and reverted partial writes: {write_exc}"
            ) from write_exc

        self_development_approval.record_lifecycle_event(
            user_id,
            approval_id,
            "applied",
            fingerprint,
        )

        verification_result = None
        if callable(post_apply_check):
            verification_result = post_apply_check(applied_entries)

        return {
            "status": "applied",
            "approval_id": approval_id,
            "change_set_sha256": fingerprint,
            "applied_count": len(applied_entries),
            "applied_entries": applied_entries,
            "post_apply_check": verification_result,
            "training_performed": False,
        }

    def rollback_change_set(
        self,
        user_id,
        approval_id,
        expected_fingerprint=None,
    ):
        """
        Restore backed-up files (or remove newly created files) after safe checks.
        """
        self._validate_user_id(user_id)
        approval_id = self.backup_manager._validate_approval_id(approval_id)

        prep = self.backup_manager.prepare_rollback(
            user_id,
            approval_id,
            expected_fingerprint=expected_fingerprint,
        )
        if not prep.get("all_checks_safe"):
            raise ValueError(
                f"Rollback blocked due to workspace conflicts: {prep['checks']}"
            )

        backup_dir = (
            self.project_root
            / self.backup_manager.BACKUP_DIRECTORY
            / approval_id
        )
        manifest, _ = self.backup_manager._read_manifest(backup_dir)
        status_by_path = {item["path"]: item["status"] for item in prep["checks"]}

        restored = []
        for entry in manifest["entries"]:
            normalized, target = self.change_set_manager._safe_target(
                entry["path"]
            )
            check_status = status_by_path.get(normalized)

            if check_status == "eligible_to_restore_original":
                bak_path = backup_dir / entry["backup_file"]
                orig_bytes = self.backup_manager._read_backup_file(
                    bak_path,
                    entry["backup_size_bytes"],
                )
                if self.backup_manager._sha256(orig_bytes) != entry["original_sha256"]:
                    raise ValueError(f"Backup hash mismatch during rollback: {normalized}")
                self._write_bytes_atomic(target, orig_bytes)
                restored.append({"path": normalized, "action": "restored_original"})
            elif check_status == "eligible_to_remove_created_file":
                if target.exists():
                    target.unlink()
                restored.append({"path": normalized, "action": "removed_created_file"})
            else:
                restored.append({"path": normalized, "action": f"unchanged ({check_status})"})

        self_development_approval.record_lifecycle_event(
            user_id,
            approval_id,
            "rolled_back",
            manifest["change_set_sha256"],
        )

        return {
            "status": "rolled_back",
            "approval_id": approval_id,
            "change_set_sha256": manifest["change_set_sha256"],
            "restored_entries": restored,
        }
