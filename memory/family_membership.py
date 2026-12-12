import copy
import json
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional


class FamilyMembershipError(ValueError):
    """Raised when a family membership operation is invalid or unauthorized."""


class FamilyMembershipManager:
    """
    Locked, fail-closed family membership store.

    identity_verifier must be a production identity verifier with contract:
        identity_verifier(user_id: int, purpose: str) -> bool

    No verifier, verifier exception, or false result denies the operation.
    Tests may inject a deterministic mock verifier.
    """

    GROUP_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
    SCHEMA_VERSION = 1

    _LOCKS = {}
    _LOCKS_GUARD = threading.Lock()

    def __init__(self, memory_dir=None, *, identity_verifier=None):
        if memory_dir is None:
            memory_dir = Path(__file__).resolve().parent
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = self.memory_dir / "family_memberships.json"
        self.lock_path = self.memory_dir / "family_memberships.json.lock"
        self.identity_verifier = identity_verifier

    @staticmethod
    def _valid_user_id(user_id):
        return (
            isinstance(user_id, int)
            and not isinstance(user_id, bool)
            and user_id > 0
        )

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def _verify(self, user_id, purpose):
        if not self._valid_user_id(user_id):
            raise FamilyMembershipError("A valid user_id is required.")
        if not callable(self.identity_verifier):
            raise FamilyMembershipError(
                "Family identity verification is unavailable; access denied."
            )
        try:
            verified = self.identity_verifier(user_id, purpose)
        except Exception as exc:
            raise FamilyMembershipError(
                "Family identity verification failed; access denied."
            ) from exc
        if verified is not True:
            raise FamilyMembershipError(
                "Family identity verification failed; access denied."
            )

    @contextmanager
    def _file_lock(self):
        key = str(self.lock_path.resolve())
        with self._LOCKS_GUARD:
            thread_lock = self._LOCKS.setdefault(key, threading.RLock())
        with thread_lock:
            with open(self.lock_path, "a+b") as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                    try:
                        yield
                    finally:
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _empty_store(self):
        return {"schema_version": self.SCHEMA_VERSION, "groups": {}}

    def _load_unlocked(self):
        if not self.store_path.exists():
            return self._empty_store()
        try:
            with self.store_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise FamilyMembershipError(
                "Family membership store is unreadable or corrupt."
            ) from exc
        if (
            not isinstance(data, dict)
            or data.get("schema_version") != self.SCHEMA_VERSION
            or not isinstance(data.get("groups"), dict)
        ):
            raise FamilyMembershipError("Invalid family membership store schema.")
        for group_id, group in data["groups"].items():
            if (
                not isinstance(group_id, str)
                or not self.GROUP_ID_PATTERN.fullmatch(group_id)
                or not isinstance(group, dict)
                or group.get("family_group_id") != group_id
                or not self._valid_user_id(group.get("owner_id"))
                or not isinstance(group.get("members"), dict)
            ):
                raise FamilyMembershipError("Invalid family group record.")
            for member_key, member in group["members"].items():
                if (
                    not isinstance(member_key, str)
                    or not isinstance(member, dict)
                    or not self._valid_user_id(member.get("user_id"))
                    or str(member["user_id"]) != member_key
                    or member.get("status") not in {"pending", "accepted", "rejected", "revoked"}
                ):
                    raise FamilyMembershipError("Invalid family member record.")
            owner_member = group["members"].get(str(group["owner_id"]))
            if not isinstance(owner_member, dict) or owner_member.get("status") != "accepted":
                raise FamilyMembershipError("Family owner membership is invalid.")
        return data

    def _save_unlocked(self, data):
        fd, temp_name = tempfile.mkstemp(
            prefix=".family_memberships_",
            suffix=".tmp",
            dir=str(self.memory_dir),
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.store_path)
            if os.name != "nt":
                try:
                    directory_fd = os.open(self.memory_dir, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                except OSError:
                    pass
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def _mutate(self, callback):
        with self._file_lock():
            data = self._load_unlocked()
            snapshot = copy.deepcopy(data)
            try:
                result, changed = callback(data)
                if changed:
                    self._save_unlocked(data)
                return result
            except Exception:
                data = snapshot
                raise

    @staticmethod
    def _group(data, family_group_id):
        if (
            not isinstance(family_group_id, str)
            or not FamilyMembershipManager.GROUP_ID_PATTERN.fullmatch(family_group_id)
        ):
            raise FamilyMembershipError("Invalid family_group_id.")
        group = data["groups"].get(family_group_id)
        if group is None:
            raise FamilyMembershipError("Family group not found.")
        return group

    def create_family_group(self, name, owner_id, *, family_group_id=None):
        self._verify(owner_id, "create_family_group")
        if not isinstance(name, str) or not name.strip():
            raise FamilyMembershipError("Family group name is required.")
        if family_group_id is None:
            import secrets
            family_group_id = f"family_{secrets.token_hex(8)}"
        if (
            not isinstance(family_group_id, str)
            or not self.GROUP_ID_PATTERN.fullmatch(family_group_id)
        ):
            raise FamilyMembershipError("Invalid family_group_id.")
        now = self._now()

        def operation(data):
            if family_group_id in data["groups"]:
                raise FamilyMembershipError("Family group already exists.")
            data["groups"][family_group_id] = {
                "family_group_id": family_group_id,
                "name": name.strip(),
                "owner_id": owner_id,
                "created_at": now,
                "updated_at": now,
                "members": {
                    str(owner_id): {
                        "user_id": owner_id,
                        "status": "accepted",
                        "invited_by": owner_id,
                        "invited_at": now,
                        "responded_at": now,
                        "updated_at": now,
                    }
                },
            }
            return copy.deepcopy(data["groups"][family_group_id]), True

        return self._mutate(operation)

    def invite_family_member(
        self, family_group_id, inviter_owner_id, target_user_id
    ):
        self._verify(inviter_owner_id, "invite_family_member")
        self._verify(target_user_id, "invite_target_validation")
        now = self._now()

        def operation(data):
            group = self._group(data, family_group_id)
            if group["owner_id"] != inviter_owner_id:
                raise FamilyMembershipError("Only the family owner may invite members.")
            if target_user_id == inviter_owner_id:
                raise FamilyMembershipError("The family owner is already a member.")
            previous = group["members"].get(str(target_user_id))
            if previous and previous.get("status") == "accepted":
                raise FamilyMembershipError("User is already an accepted member.")
            group["members"][str(target_user_id)] = {
                "user_id": target_user_id,
                "status": "pending",
                "invited_by": inviter_owner_id,
                "invited_at": now,
                "responded_at": None,
                "updated_at": now,
            }
            group["updated_at"] = now
            return copy.deepcopy(group["members"][str(target_user_id)]), True

        return self._mutate(operation)

    def accept_family_invitation(self, family_group_id, member_user_id):
        self._verify(member_user_id, "accept_family_invitation")
        now = self._now()

        def operation(data):
            group = self._group(data, family_group_id)
            member = group["members"].get(str(member_user_id))
            if not member or member.get("status") != "pending":
                raise FamilyMembershipError("No pending invitation exists.")
            member.update(status="accepted", responded_at=now, updated_at=now)
            group["updated_at"] = now
            return copy.deepcopy(member), True

        return self._mutate(operation)

    def reject_family_invitation(self, family_group_id, member_user_id):
        self._verify(member_user_id, "reject_family_invitation")
        now = self._now()

        def operation(data):
            group = self._group(data, family_group_id)
            member = group["members"].get(str(member_user_id))
            if not member or member.get("status") != "pending":
                raise FamilyMembershipError("No pending invitation exists.")
            member.update(status="rejected", responded_at=now, updated_at=now)
            group["updated_at"] = now
            return copy.deepcopy(member), True

        return self._mutate(operation)

    def revoke_family_membership(self, family_group_id, owner_id, target_user_id):
        self._verify(owner_id, "revoke_family_membership")
        self._verify(target_user_id, "invite_target_validation")
        now = self._now()

        def operation(data):
            group = self._group(data, family_group_id)
            if group["owner_id"] != owner_id:
                raise FamilyMembershipError("Only the family owner may revoke membership.")
            if target_user_id == owner_id:
                raise FamilyMembershipError("The family owner cannot revoke their own membership.")
            member = group["members"].get(str(target_user_id))
            if not member or member.get("status") not in {"pending", "accepted"}:
                raise FamilyMembershipError("No revocable membership exists.")
            member.update(status="revoked", updated_at=now)
            group["updated_at"] = now
            return copy.deepcopy(member), True

        return self._mutate(operation)

    def is_accepted_member(self, family_group_id, user_id):
        try:
            self._verify(user_id, "family_membership_check")
        except FamilyMembershipError:
            return False
        with self._file_lock():
            data = self._load_unlocked()
            group = data["groups"].get(family_group_id)
            if not isinstance(group, dict):
                return False
            member = group.get("members", {}).get(str(user_id))
            return isinstance(member, dict) and member.get("status") == "accepted"

    def get_family_group(self, family_group_id):
        with self._file_lock():
            data = self._load_unlocked()
            return copy.deepcopy(self._group(data, family_group_id))
