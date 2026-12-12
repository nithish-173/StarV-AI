import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class PermissionManager:

    _thread_lock = threading.RLock()
    _lock_timeout_seconds = 10
    _lock_poll_interval = 0.05

    def __init__(self):
        self.permission_file = (
            Path(__file__).parent / "permissions.json"
        )
        self.permissions = self._load_permissions()

    @staticmethod
    def _validate_permissions(permissions):
        if not isinstance(permissions, dict):
            raise ValueError("Permissions configuration must be a dictionary.")

        validated = {}

        for resource, allowed in permissions.items():
            if not isinstance(resource, str) or not resource.strip():
                raise ValueError("Permission names must be non-empty strings.")

            if type(allowed) is not bool:
                raise ValueError(
                    f"Permission '{resource}' must have a Boolean value."
                )

            validated[resource] = allowed

        return validated

    @contextmanager
    def _file_lock(self):
        self.permission_file.parent.mkdir(parents=True, exist_ok=True)

        lock_path = self.permission_file.with_name(
            self.permission_file.name + ".lock"
        )

        with self._thread_lock:
            with open(lock_path, "a+b") as lock_handle:
                acquired = False
                deadline = time.monotonic() + self._lock_timeout_seconds

                try:
                    if os.name == "nt":
                        while not acquired:
                            lock_handle.seek(0)

                            try:
                                msvcrt.locking(
                                    lock_handle.fileno(),
                                    msvcrt.LK_NBLCK,
                                    1,
                                )
                                acquired = True

                            except OSError:
                                if time.monotonic() >= deadline:
                                    raise TimeoutError(
                                        "Timed out waiting for permissions file lock."
                                    )

                                time.sleep(self._lock_poll_interval)

                    else:
                        while not acquired:
                            try:
                                fcntl.flock(
                                    lock_handle.fileno(),
                                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                                )
                                acquired = True

                            except BlockingIOError:
                                if time.monotonic() >= deadline:
                                    raise TimeoutError(
                                        "Timed out waiting for permissions file lock."
                                    )

                                time.sleep(self._lock_poll_interval)

                    yield

                finally:
                    if acquired:
                        if os.name == "nt":
                            lock_handle.seek(0)
                            msvcrt.locking(
                                lock_handle.fileno(),
                                msvcrt.LK_UNLCK,
                                1,
                            )
                        else:
                            fcntl.flock(
                                lock_handle.fileno(),
                                fcntl.LOCK_UN,
                            )

    def _load_permissions_unlocked(self):
        if not self.permission_file.exists():
            return {}

        try:
            with open(self.permission_file, "r", encoding="utf-8") as file:
                permissions = json.load(file)

            return self._validate_permissions(permissions)

        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(
                "Permissions configuration is corrupted or invalid."
            ) from exc

    def _load_permissions(self):
        with self._file_lock():
            return self._load_permissions_unlocked()

    def _save_permissions_unlocked(self, permissions):
        validated = self._validate_permissions(permissions)
        self.permission_file.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.permission_file.parent,
                prefix=".permissions_",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:

                temporary_path = Path(temporary_file.name)

                json.dump(validated, temporary_file, indent=4)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, self.permission_file)
            temporary_path = None

        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def _save_permissions(self, permissions=None):
        if permissions is None:
            permissions = self.permissions

        validated = self._validate_permissions(permissions)

        with self._file_lock():
            self._save_permissions_unlocked(validated)

        self.permissions = validated

    @staticmethod
    def _validate_resource(resource):
        if not isinstance(resource, str) or not resource.strip():
            raise ValueError("Permission name must be a non-empty string.")

        return resource

    def _update_permission(self, resource, allowed):
        resource = self._validate_resource(resource)

        with self._file_lock():
            latest_permissions = self._load_permissions_unlocked()
            latest_permissions[resource] = allowed

            self._save_permissions_unlocked(latest_permissions)
            self.permissions = latest_permissions

    def allow(self, resource):
        self._update_permission(resource, True)

    def deny(self, resource):
        self._update_permission(resource, False)

    def is_allowed(self, resource):
        if not isinstance(resource, str) or not resource.strip():
            return False

        latest_permissions = self._load_permissions()
        self.permissions = latest_permissions

        normalized_resource = resource.lower().strip()

        for permission, allowed in latest_permissions.items():
            if permission.lower().strip() == normalized_resource:
                return type(allowed) is bool and allowed is True

        return False

    def get_permissions(self):
        latest_permissions = self._load_permissions()
        self.permissions = latest_permissions
        return dict(latest_permissions)
