import errno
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


class SecurityManager:

    DEFAULT_SETTINGS = {
        "computer_control": False,
        "file_access": False,
        "code_execution": False,
        "external_application_access": False,
        "build_approval_required": True,
    }

    _thread_lock = threading.RLock()
    _lock_timeout_seconds = 10
    _lock_poll_interval = 0.05

    def __init__(self):
        self.security_file = Path(__file__).parent / "security_settings.json"
        self.lock_file = self.security_file.with_name(
            self.security_file.name + ".lock"
        )
        self.settings = self._load()

    @classmethod
    def _validate_settings(cls, settings):
        if not isinstance(settings, dict):
            raise ValueError(
                "Security configuration must be a dictionary."
            )

        unknown_keys = set(settings) - set(cls.DEFAULT_SETTINGS)

        if unknown_keys:
            raise ValueError(
                f"Unknown security settings: {sorted(unknown_keys)}"
            )

        for key, value in settings.items():
            if type(value) is not bool:
                raise ValueError(
                    f"Security setting '{key}' must be a Boolean."
                )

        validated = dict(cls.DEFAULT_SETTINGS)
        validated.update(settings)
        return validated

    @contextmanager
    def _file_lock(self):
        self.security_file.parent.mkdir(parents=True, exist_ok=True)

        with self._thread_lock:
            lock_path = getattr(self, "lock_file", self.security_file.with_name(self.security_file.name + ".lock"))
            with open(lock_path, "a+b") as lock_handle:
                acquired = False
                deadline = time.monotonic() + self._lock_timeout_seconds

                if os.name == "nt":
                    lock_handle.seek(0, os.SEEK_END)

                    if lock_handle.tell() == 0:
                        lock_handle.write(b"\0")
                        lock_handle.flush()

                    try:
                        while not acquired:
                            lock_handle.seek(0)

                            try:
                                msvcrt.locking(
                                    lock_handle.fileno(),
                                    msvcrt.LK_NBLCK,
                                    1,
                                )
                                acquired = True

                            except OSError as exc:
                                is_contention = (
                                    isinstance(exc, PermissionError)
                                    or exc.errno in {
                                        errno.EACCES,
                                        errno.EAGAIN,
                                        errno.EDEADLK,
                                    }
                                )
                                if not is_contention:
                                    raise

                                if time.monotonic() >= deadline:
                                    raise TimeoutError(
                                        "Timed out waiting for security settings file lock."
                                    ) from exc

                                time.sleep(self._lock_poll_interval)

                        yield
                    finally:
                        if acquired:
                            lock_handle.seek(0)
                            msvcrt.locking(
                                lock_handle.fileno(),
                                msvcrt.LK_UNLCK,
                                1,
                            )

                else:
                    try:
                        while not acquired:
                            try:
                                fcntl.flock(
                                    lock_handle.fileno(),
                                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                                )
                                acquired = True

                            except BlockingIOError as exc:
                                if time.monotonic() >= deadline:
                                    raise TimeoutError(
                                        "Timed out waiting for security settings file lock."
                                    ) from exc

                                time.sleep(self._lock_poll_interval)

                        yield
                    finally:
                        if acquired:
                            fcntl.flock(
                                lock_handle.fileno(),
                                fcntl.LOCK_UN,
                            )

    def _read_settings_unlocked(self):
        if not self.security_file.exists():
            return dict(self.DEFAULT_SETTINGS)

        try:
            with open(
                self.security_file,
                "r",
                encoding="utf-8",
            ) as file:
                loaded_settings = json.load(file)

            return self._validate_settings(loaded_settings)

        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(
                "Security configuration is corrupted or invalid."
            ) from exc

    def _load(self):
        with self._file_lock():
            settings = self._read_settings_unlocked()

            if not self.security_file.exists():
                self._save_unlocked(settings)

            return settings

    def _save_unlocked(self, settings):
        validated = self._validate_settings(settings)

        self.security_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.security_file.parent,
                prefix=".security_settings_",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:

                temporary_path = Path(temporary_file.name)

                json.dump(
                    validated,
                    temporary_file,
                    indent=4,
                )

                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, self.security_file)
            temporary_path = None

        finally:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

    def _save(self, settings=None):
        with self._file_lock():
            if settings is None:
                settings = self._read_settings_unlocked()

            self._save_unlocked(settings)
            self.settings = self._validate_settings(settings)

    def is_enabled(self, permission):
        if (
            not isinstance(permission, str)
            or permission not in self.DEFAULT_SETTINGS
        ):
            return False

        try:
            with self._file_lock():
                latest = self._read_settings_unlocked()

                if not self.security_file.exists():
                    self._save_unlocked(latest)

                self.settings = latest
                return latest.get(permission) is True

        except Exception:
            return False

    def _update_setting(self, permission, enabled):
        if (
            not isinstance(permission, str)
            or permission not in self.DEFAULT_SETTINGS
        ):
            raise ValueError(
                f"Unknown security permission: {permission}"
            )

        with self._file_lock():
            latest = self._read_settings_unlocked()
            latest[permission] = enabled

            self._save_unlocked(latest)
            self.settings = self._validate_settings(latest)

    def enable(self, permission):
        self._update_setting(permission, True)

    def disable(self, permission):
        self._update_setting(permission, False)

    def get_settings(self):
        with self._file_lock():
            latest = self._read_settings_unlocked()

            if not self.security_file.exists():
                self._save_unlocked(latest)

            self.settings = latest
            return dict(latest)

