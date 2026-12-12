import json
import os
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class SelfImprovement:
    """Tracks learning/evaluation results with optional atomic JSON persistence."""

    _LOCKS = {}
    _LOCKS_GUARD = threading.Lock()

    def __init__(self, history_file=None):
        self.history_file = Path(history_file) if history_file is not None else None
        if self.history_file is not None:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            self.lock_file = Path(f"{self.history_file}.lock")
            self.history = self._load_history()
        else:
            self.lock_file = None
            self.history = []

    @contextmanager
    def _file_lock(self):
        if self.lock_file is None:
            yield
            return
        key = str(self.lock_file.resolve())
        with self._LOCKS_GUARD:
            thread_lock = self._LOCKS.setdefault(key, threading.RLock())
        with thread_lock:
            with open(self.lock_file, "a+b") as lock_handle:
                lock_handle.seek(0, os.SEEK_END)
                if lock_handle.tell() == 0:
                    lock_handle.write(b"\0")
                    lock_handle.flush()
                lock_handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(lock_handle.fileno(), msvcrt.LK_LOCK, 1)
                    try:
                        yield
                    finally:
                        lock_handle.seek(0)
                        msvcrt.locking(lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def _load_history(self):
        with self._file_lock():
            if not self.history_file.exists():
                return []
            try:
                with open(self.history_file, "r", encoding="utf-8") as file:
                    data = json.load(file)
                return data if isinstance(data, list) else []
            except (json.JSONDecodeError, OSError):
                return []

    def _save_history_unlocked(self):
        fd, temp_name = tempfile.mkstemp(
            prefix=".self_imp_",
            suffix=".tmp",
            dir=str(self.history_file.parent),
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                json.dump(self.history, file, indent=4, ensure_ascii=False)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, self.history_file)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def record_result(
        self,
        task,
        success,
        score=None,
        feedback=None,
    ):
        result = {
            "task": task,
            "success": success,
            "score": score,
            "feedback": feedback or [],
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        if self.history_file is not None:
            with self._file_lock():
                if self.history_file.exists():
                    try:
                        with open(self.history_file, "r", encoding="utf-8") as f:
                            loaded = json.load(f)
                        if isinstance(loaded, list):
                            self.history = loaded
                    except (json.JSONDecodeError, OSError):
                        pass
                self.history.append(result)
                self._save_history_unlocked()
        else:
            self.history.append(result)

        return result

    def analyze_performance(self):
        if not self.history:
            return {
                "total": 0,
                "successful": 0,
                "failed": 0,
                "success_rate": 0.0,
            }

        successful = sum(
            1
            for item in self.history
            if item["success"]
        )

        total = len(self.history)
        failed = total - successful

        return {
            "total": total,
            "successful": successful,
            "failed": failed,
            "success_rate": round(
                (successful / total) * 100,
                2,
            ),
        }

    def identify_failures(self):
        return [
            item
            for item in self.history
            if not item["success"]
        ]

    def suggest_improvements(self):
        failures = self.identify_failures()

        if not failures:
            return [
                "No recurring failures detected.",
                "Continue benchmarking current performance.",
            ]

        suggestions = []

        for failure in failures:
            suggestions.append(
                {
                    "task": failure["task"],
                    "suggestion": (
                        "Review the failure, "
                        "identify the root cause, "
                        "and create a corrective test."
                    ),
                }
            )

        return suggestions

    def compare_periods(
        self,
        previous_success_rate,
        current_success_rate,
    ):
        improvement = (
            current_success_rate
            - previous_success_rate
        )

        if improvement > 0:
            trend = "IMPROVING"
        elif improvement < 0:
            trend = "DECLINING"
        else:
            trend = "STABLE"

        return {
            "previous": previous_success_rate,
            "current": current_success_rate,
            "improvement": round(
                improvement,
                2,
            ),
            "trend": trend,
        }

    def get_history(self):
        return list(self.history)
