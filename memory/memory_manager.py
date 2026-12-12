import copy
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class MemoryStoreCorruptionError(ValueError):
    """Raised when persisted memory data is corrupt or structurally invalid."""


class MemoryManager:
    """
    Multi-type memory foundation for Personal-AI.

    Memory types:
        working      - current task/context
        episodic     - past experiences/tasks
        semantic     - stable learned facts
        procedural   - successful workflows/patterns
        preferences  - user-controlled preferences
    """

    MEMORY_TYPES = (
        "working",
        "episodic",
        "semantic",
        "procedural",
        "preferences",
    )

    _LOCKS = {}
    _LOCKS_GUARD = threading.Lock()

    def __init__(self, memory_dir=None):
        if memory_dir is None:
            memory_dir = Path(__file__).resolve().parent

        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)

        self.memory_file = self.memory_dir / "multi_memory.json"
        self.lock_file = self.memory_dir / "multi_memory.json.lock"
        self.memories = self._load()

    def _empty_store(self):
        return {memory_type: [] for memory_type in self.MEMORY_TYPES}

    @contextmanager
    def _file_lock(self):
        """
        Serialize access within this process and across processes.
        The lock file is deliberately persistent; deleting it can split locks.
        """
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
                    msvcrt.locking(
                        lock_handle.fileno(),
                        msvcrt.LK_LOCK,
                        1,
                    )
                    try:
                        yield
                    finally:
                        lock_handle.seek(0)
                        msvcrt.locking(
                            lock_handle.fileno(),
                            msvcrt.LK_UNLCK,
                            1,
                        )
                else:
                    import fcntl
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def _validate_store(self, data):
        if not isinstance(data, dict):
            raise MemoryStoreCorruptionError(
                "Memory store must contain a JSON object."
            )

        expected = set(self.MEMORY_TYPES)
        actual = set(data)

        if actual != expected:
            missing = sorted(expected - actual)
            unknown = sorted(actual - expected)
            raise MemoryStoreCorruptionError(
                f"Invalid memory store categories. "
                f"Missing={missing}; unknown={unknown}"
            )

        validated = {}

        for memory_type in self.MEMORY_TYPES:
            entries = data[memory_type]

            if not isinstance(entries, list):
                raise MemoryStoreCorruptionError(
                    f"Memory category '{memory_type}' must be a list."
                )

            seen_ids = set()

            for index, entry in enumerate(entries):
                location = f"{memory_type}[{index}]"

                if not isinstance(entry, dict):
                    raise MemoryStoreCorruptionError(
                        f"Memory entry {location} must be an object."
                    )

                required = {"id", "content", "metadata", "created_at"}
                missing_fields = required - set(entry)

                if missing_fields:
                    raise MemoryStoreCorruptionError(
                        f"Memory entry {location} is missing fields: "
                        f"{sorted(missing_fields)}"
                    )

                entry_id = entry["id"]

                if (
                    isinstance(entry_id, bool)
                    or not isinstance(entry_id, int)
                    or entry_id < 1
                ):
                    raise MemoryStoreCorruptionError(
                        f"Memory entry {location} has an invalid ID."
                    )

                if entry_id in seen_ids:
                    raise MemoryStoreCorruptionError(
                        f"Duplicate memory ID {entry_id} in {memory_type}."
                    )
                seen_ids.add(entry_id)

                if not isinstance(entry["metadata"], dict):
                    raise MemoryStoreCorruptionError(
                        f"Memory entry {location} metadata must be an object."
                    )

                timestamp = entry["created_at"]
                if not isinstance(timestamp, str) or not timestamp.strip():
                    raise MemoryStoreCorruptionError(
                        f"Memory entry {location} has an invalid timestamp."
                    )

                try:
                    parsed = datetime.fromisoformat(
                        timestamp.replace("Z", "+00:00")
                    )
                except ValueError as exc:
                    raise MemoryStoreCorruptionError(
                        f"Memory entry {location} timestamp is invalid."
                    ) from exc

                if parsed.tzinfo is None or parsed.utcoffset() is None:
                    raise MemoryStoreCorruptionError(
                        f"Memory entry {location} timestamp must include a timezone."
                    )

                if "updated_at" in entry:
                    updated_at = entry["updated_at"]
                    if not isinstance(updated_at, str) or not updated_at.strip():
                        raise MemoryStoreCorruptionError(
                            f"Memory entry {location} has an invalid updated_at timestamp."
                        )
                    try:
                        parsed_updated = datetime.fromisoformat(
                            updated_at.replace("Z", "+00:00")
                        )
                    except ValueError as exc:
                        raise MemoryStoreCorruptionError(
                            f"Memory entry {location} updated_at timestamp is invalid."
                        ) from exc
                    if parsed_updated.tzinfo is None or parsed_updated.utcoffset() is None:
                        raise MemoryStoreCorruptionError(
                            f"Memory entry {location} updated_at must include a timezone."
                        )

            validated[memory_type] = entries

        return validated

    def _load_unlocked(self):
        if not self.memory_file.exists():
            return self._empty_store()

        try:
            with open(self.memory_file, "r", encoding="utf-8") as file:
                data = json.load(file)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise MemoryStoreCorruptionError(
                f"Memory file is corrupt or is not valid UTF-8: {self.memory_file}"
            ) from exc

        return self._validate_store(data)

    def _load(self):
        with self._file_lock():
            return self._load_unlocked()

    def _save_unlocked(self):
        self._validate_store(self.memories)

        fd, temp_name = tempfile.mkstemp(
            prefix=".multi_memory_",
            suffix=".tmp",
            dir=str(self.memory_dir),
        )
        temp_path = Path(temp_name)

        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                json.dump(
                    self.memories,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())

            os.replace(temp_path, self.memory_file)

            # Directory fsync improves rename durability on POSIX systems.
            if os.name != "nt":
                try:
                    directory_fd = os.open(
                        self.memory_dir,
                        os.O_RDONLY,
                    )
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                except OSError:
                    # The atomic replacement has already committed.
                    pass

        finally:
            if temp_path.exists():
                temp_path.unlink()

    def _save(self):
        with self._file_lock():
            self._save_unlocked()

    def _mutate(self, operation):
        """
        Reload, mutate and persist under one lock.
        On a failed persistence operation, restore the previous RAM snapshot.
        """
        with self._file_lock():
            latest = self._load_unlocked()
            self.memories = latest
            previous = copy.deepcopy(latest)

            try:
                result, changed = operation()
                if changed:
                    self._save_unlocked()
                return result
            except Exception:
                self.memories = previous
                raise

    def add(
        self,
        memory_type: str,
        content: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self._validate_type(memory_type)

        def operation():
            entry = {
                "id": self._next_id(memory_type),
                "content": content,
                "metadata": metadata or {},
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self.memories[memory_type].append(entry)
            return entry, True

        return self._mutate(operation)

    def update_entry(self, memory_type: str, memory_id: int, updater_fn):
        """
        Atomically update one entry under the store lock.

        ``updater_fn`` receives a deep copy of the existing entry. It may mutate
        and return that dictionary, or return a replacement dictionary. The
        entry ID and creation timestamp are immutable.
        """
        self._validate_type(memory_type)
        if (
            isinstance(memory_id, bool)
            or not isinstance(memory_id, int)
            or memory_id < 1
        ):
            raise ValueError("memory_id must be a positive integer.")
        if not callable(updater_fn):
            raise TypeError("updater_fn must be callable.")

        def operation():
            for index, existing in enumerate(self.memories[memory_type]):
                if existing.get("id") != memory_id:
                    continue

                working_copy = copy.deepcopy(existing)
                updated = updater_fn(working_copy)
                if updated is None:
                    updated = working_copy
                if not isinstance(updated, dict):
                    raise TypeError("updater_fn must return a dict or None.")
                if updated.get("id") != existing.get("id"):
                    raise ValueError("Memory entry ID cannot be changed.")
                if updated.get("created_at") != existing.get("created_at"):
                    raise ValueError("Memory entry created_at cannot be changed.")
                if not isinstance(updated.get("metadata"), dict):
                    raise ValueError("Memory entry metadata must remain a dict.")

                self.memories[memory_type][index] = copy.deepcopy(updated)
                return copy.deepcopy(updated), True

            raise KeyError(
                f"Memory entry not found: {memory_type}/{memory_id}"
            )

        return self._mutate(operation)

    def purge_entries(self, memory_type: str, predicate_fn):
        """Atomically remove entries matching ``predicate_fn``."""
        self._validate_type(memory_type)
        if not callable(predicate_fn):
            raise TypeError("predicate_fn must be callable.")

        def operation():
            kept = []
            removed = []
            for entry in self.memories[memory_type]:
                candidate = copy.deepcopy(entry)
                if predicate_fn(candidate):
                    removed.append(copy.deepcopy(entry))
                else:
                    kept.append(entry)

            if removed:
                self.memories[memory_type] = kept
            return removed, bool(removed)

        return self._mutate(operation)

    def get(self, memory_type: str):
        self._validate_type(memory_type)
        with self._file_lock():
            self.memories = self._load_unlocked()
            return list(self.memories[memory_type])

    def latest(self, memory_type: str, limit: int = 10):
        self._validate_type(memory_type)
        with self._file_lock():
            self.memories = self._load_unlocked()
            return self.memories[memory_type][-max(1, limit):]

    def search(self, memory_type: str, query: str):
        self._validate_type(memory_type)

        with self._file_lock():
            self.memories = self._load_unlocked()

            query_tokens = set(
                token.lower()
                for token in str(query).split()
                if token.strip()
            )

            results = []

            for entry in self.memories[memory_type]:
                searchable = json.dumps(
                    entry.get("content", ""),
                    ensure_ascii=False,
                ).lower()

                score = sum(
                    1 for token in query_tokens
                    if token in searchable
                )

                if score > 0:
                    results.append((score, entry))

            results.sort(key=lambda item: item[0], reverse=True)
            return [entry for _, entry in results]

    def forget(self, memory_type: str, memory_id: int):
        self._validate_type(memory_type)

        def operation():
            original = self.memories[memory_type]
            filtered = [
                entry
                for entry in original
                if entry.get("id") != memory_id
            ]

            changed = len(filtered) != len(original)

            if changed:
                self.memories[memory_type] = filtered

            return changed, changed

        return self._mutate(operation)

    def clear(self, memory_type: str):
        self._validate_type(memory_type)

        def operation():
            self.memories[memory_type] = []
            return None, True

        return self._mutate(operation)

    def summary(self):
        with self._file_lock():
            self.memories = self._load_unlocked()
            return {
                memory_type: len(self.memories[memory_type])
                for memory_type in self.MEMORY_TYPES
            }

    def _next_id(self, memory_type):
        entries = self.memories[memory_type]

        if not entries:
            return 1

        numeric_ids = [
            entry.get("id", 0)
            for entry in entries
            if (
                isinstance(entry.get("id", 0), int)
                and not isinstance(entry.get("id", 0), bool)
            )
        ]

        return max(numeric_ids, default=0) + 1

    def _validate_type(self, memory_type):
        if memory_type not in self.MEMORY_TYPES:
            raise ValueError(
                f"Unknown memory type: {memory_type}. "
                f"Expected one of: {', '.join(self.MEMORY_TYPES)}"
            )
