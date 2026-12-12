import copy
import json
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class UnknownQuestionManager:
    """
    Lock-safe runtime queue for unknown questions awaiting research and owner review.

    Operational writes go to a non-protected runtime JSON file (default:
    ``data/unknown_questions_queue.json``) rather than mutating protected
    ``learning/evaluation/`` benchmark assets.
    """

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DEFAULT_QUEUE_FILE = PROJECT_ROOT / "data" / "unknown_questions_queue.json"
    LEGACY_EVALUATION_FILE = (
        Path(__file__).resolve().parent / "evaluation" / "unknown_questions.json"
    )

    _IGNORED_PHRASES = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
        "how are you",
        "thanks",
        "thank you",
        "bye",
        "goodbye",
        "see you",
    }

    _LOCKS = {}
    _LOCKS_GUARD = threading.Lock()

    def __init__(self, queue_file=None, legacy_file=None):
        self.file = Path(queue_file) if queue_file is not None else self.DEFAULT_QUEUE_FILE
        self.legacy_file = (
            Path(legacy_file)
            if legacy_file is not None
            else self.LEGACY_EVALUATION_FILE
        )
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.lock_file = Path(f"{self.file}.lock")
        self.questions = self._load()

    @contextmanager
    def _file_lock(self):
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

    def _load_unlocked(self, path=None):
        target = path or self.file
        if not target.exists():
            return []
        try:
            with open(target, "r", encoding="utf-8") as file:
                data = json.load(file)
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def _load(self):
        with self._file_lock():
            return self._load_unlocked()

    def _save_unlocked(self):
        fd, temp_name = tempfile.mkstemp(
            prefix=".unknown_q_",
            suffix=".tmp",
            dir=str(self.file.parent),
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                json.dump(
                    self.questions,
                    file,
                    indent=4,
                    ensure_ascii=False,
                )
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, self.file)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def _mutate(self, operation):
        with self._file_lock():
            self.questions = self._load_unlocked()
            previous = copy.deepcopy(self.questions)
            try:
                result, changed = operation()
                if changed:
                    self._save_unlocked()
                return result
            except Exception:
                self.questions = previous
                raise

    @classmethod
    def should_ignore_question(cls, question):
        if not isinstance(question, str):
            return True
        cleaned = question.strip()
        if len(cleaned) < 3:
            return True
        lowered = re.sub(r"[!?.,]+$", "", cleaned.lower()).strip()
        if lowered in cls._IGNORED_PHRASES:
            return True
        if lowered.startswith(("remember ", "forget ")):
            return True
        return False

    @staticmethod
    def _next_id(items):
        ids = [
            item.get("id", 0)
            for item in items
            if isinstance(item.get("id"), int) and not isinstance(item.get("id"), bool)
        ]
        return max(ids, default=0) + 1

    def _find_index(self, question_or_id):
        if isinstance(question_or_id, int) and not isinstance(question_or_id, bool):
            for idx, item in enumerate(self.questions):
                if item.get("id") == question_or_id:
                    return idx
            return None

        target = str(question_or_id or "").strip().lower()
        if not target:
            return None
        for idx, item in enumerate(self.questions):
            if str(item.get("question", "")).strip().lower() == target:
                return idx
        return None

    def add_question(self, question):
        if not isinstance(question, str):
            return None
        cleaned = question.strip()
        if self.should_ignore_question(cleaned):
            return None

        def operation():
            existing_idx = self._find_index(cleaned)
            if existing_idx is not None:
                return copy.deepcopy(self.questions[existing_idx]), False

            now = datetime.now(timezone.utc).isoformat()
            entry = {
                "id": self._next_id(self.questions),
                "question": cleaned,
                "status": "PENDING_RESEARCH",
                "answer": None,
                "sources": [],
                "confidence": 0.0,
                "created_at": now,
                "updated_at": now,
                "learned_at": None,
                "rejection_reason": None,
            }
            self.questions.append(entry)
            return copy.deepcopy(entry), True

        return self._mutate(operation)

    def get_question(self, question_or_id):
        with self._file_lock():
            self.questions = self._load_unlocked()
            idx = self._find_index(question_or_id)
            return copy.deepcopy(self.questions[idx]) if idx is not None else None

    def get_pending_questions(self):
        return self.list_questions(status="PENDING_RESEARCH")

    def list_questions(self, status=None, include_legacy=False):
        with self._file_lock():
            self.questions = self._load_unlocked()
            items = [
                copy.deepcopy(item)
                for item in self.questions
                if status is None or item.get("status") == status
            ]

        if include_legacy and self.legacy_file and self.legacy_file.exists():
            legacy_items = self._load_unlocked(self.legacy_file)
            for item in legacy_items:
                if status is None or item.get("status") == status:
                    tagged = copy.deepcopy(item)
                    tagged["legacy_read_only"] = True
                    items.append(tagged)

        return items

    def mark_researched(
        self,
        question_or_id,
        answer,
        sources=None,
        confidence=0.0,
    ):
        def operation():
            idx = self._find_index(question_or_id)
            if idx is None:
                return None, False
            now = datetime.now(timezone.utc).isoformat()
            item = self.questions[idx]
            item["answer"] = answer
            item["sources"] = list(sources or [])
            item["confidence"] = float(confidence)
            item["status"] = "RESEARCHED"
            item["updated_at"] = now
            return copy.deepcopy(item), True

        return self._mutate(operation)

    def mark_approved(self, question_or_id, promoted_topic=None):
        def operation():
            idx = self._find_index(question_or_id)
            if idx is None:
                return None, False
            now = datetime.now(timezone.utc).isoformat()
            item = self.questions[idx]
            item["status"] = "APPROVED"
            item["learned_at"] = now
            item["updated_at"] = now
            if promoted_topic is not None:
                item["promoted_topic"] = promoted_topic
            return copy.deepcopy(item), True

        return self._mutate(operation)

    def mark_rejected(self, question_or_id, reason=""):
        def operation():
            idx = self._find_index(question_or_id)
            if idx is None:
                return None, False
            now = datetime.now(timezone.utc).isoformat()
            item = self.questions[idx]
            item["status"] = "REJECTED"
            item["rejection_reason"] = str(reason or "").strip() or None
            item["updated_at"] = now
            return copy.deepcopy(item), True

        return self._mutate(operation)

    def get_all(self):
        return self.list_questions()
