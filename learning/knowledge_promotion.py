import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

from agent.memory_integration import MemoryIntegration
from learning.unknown_question_manager import UnknownQuestionManager


class KnowledgePromotionManager:
    """
    Owner-reviewed promotion of researched unknown questions into StarV knowledge
    and Work 7 Knowledge Memory. Never auto-promotes unapproved candidates or
    touches training/evaluation datasets.
    """

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DEFAULT_KNOWLEDGE_FILE = PROJECT_ROOT / "knowledge" / "knowledge.json"
    _LOCKS = {}
    _LOCKS_GUARD = threading.Lock()

    def __init__(
        self,
        unknown_questions=None,
        knowledge_file=None,
        memory_integration=None,
        knowledge_graph=None,
        on_promoted=None,
    ):
        self.unknown_questions = (
            unknown_questions
            if unknown_questions is not None
            else UnknownQuestionManager()
        )
        self.knowledge_file = (
            Path(knowledge_file)
            if knowledge_file is not None
            else self.DEFAULT_KNOWLEDGE_FILE
        )
        self.knowledge_file.parent.mkdir(parents=True, exist_ok=True)
        self.lock_file = Path(f"{self.knowledge_file}.lock")
        self.memory_integration = memory_integration
        self.knowledge_graph = knowledge_graph
        self.on_promoted = on_promoted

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

    def _load_knowledge_unlocked(self):
        if not self.knowledge_file.exists():
            return {"topics": []}
        try:
            with open(self.knowledge_file, "r", encoding="utf-8") as file:
                data = json.load(file)
            if isinstance(data, dict):
                if isinstance(data.get("topics"), list):
                    return data
                return data
        except (json.JSONDecodeError, OSError):
            pass
        return {"topics": []}

    def _save_knowledge_unlocked(self, data):
        fd, temp_name = tempfile.mkstemp(
            prefix=".knowledge_",
            suffix=".tmp",
            dir=str(self.knowledge_file.parent),
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                json.dump(data, file, indent=4, ensure_ascii=False)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, self.knowledge_file)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def list_candidates(self, status=None, include_legacy=False):
        return self.unknown_questions.list_questions(
            status=status,
            include_legacy=include_legacy,
        )

    def approve_and_promote(
        self,
        question_or_id,
        *,
        owner_id,
        agent_id="main_chat",
        topic_name=None,
        description=None,
        store_in_knowledge_memory=True,
    ):
        if (
            not isinstance(owner_id, int)
            or isinstance(owner_id, bool)
            or owner_id <= 0
        ):
            raise ValueError("A valid authenticated owner_id is required to promote knowledge.")

        item = self.unknown_questions.get_question(question_or_id)
        if item is None:
            raise KeyError(f"Unknown question candidate not found: {question_or_id}")

        if item.get("status") == "REJECTED":
            raise ValueError("Rejected candidates cannot be promoted directly.")

        resolved_description = (
            str(description).strip()
            if isinstance(description, str) and description.strip()
            else str(item.get("answer") or "").strip()
        )
        if not resolved_description:
            raise ValueError(
                "A researched or owner-verified description is required before promotion."
            )

        resolved_name = (
            str(topic_name).strip()
            if isinstance(topic_name, str) and topic_name.strip()
            else item["question"]
        )

        with self._file_lock():
            data = self._load_knowledge_unlocked()
            if isinstance(data.get("topics"), list):
                topics = data["topics"]
                updated_existing = False
                for topic in topics:
                    if str(topic.get("name", "")).strip().lower() == resolved_name.lower():
                        topic["description"] = resolved_description
                        examples = topic.get("examples")
                        if not isinstance(examples, list):
                            examples = []
                        if item["question"] not in examples:
                            examples.append(item["question"])
                        topic["examples"] = examples
                        updated_existing = True
                        break

                if not updated_existing:
                    topics.append({
                        "name": resolved_name,
                        "description": resolved_description,
                        "examples": [item["question"]],
                    })
            else:
                existing_key = next(
                    (
                        key
                        for key in data
                        if str(key).strip().lower() == resolved_name.lower()
                    ),
                    resolved_name,
                )
                existing_entry = data.get(existing_key)
                examples = (
                    list(existing_entry.get("examples", []))
                    if isinstance(existing_entry, dict)
                    and isinstance(existing_entry.get("examples"), list)
                    else []
                )
                if item["question"] not in examples:
                    examples.append(item["question"])
                data[existing_key] = {
                    "description": resolved_description,
                    "examples": examples,
                }

            self._save_knowledge_unlocked(data)
            if isinstance(data.get("topics"), list):
                existing_topic_names = [
                    str(t.get("name", "")).strip()
                    for t in data["topics"]
                    if isinstance(t, dict) and t.get("name")
                ]
            else:
                existing_topic_names = [str(k).strip() for k in data.keys()]

        connected_relationships = 0
        if self.knowledge_graph is not None and hasattr(self.knowledge_graph, "connect_topic_concepts"):
            graph_result = self.knowledge_graph.connect_topic_concepts(
                resolved_name,
                resolved_description,
                existing_topics=existing_topic_names,
            )
            if isinstance(graph_result, dict):
                connected_relationships = len(graph_result.get("relationships", []))

        if callable(self.on_promoted):
            try:
                self.on_promoted()
            except Exception:
                pass

        memory_entry = None
        if store_in_knowledge_memory:
            integration = (
                self.memory_integration
                if isinstance(self.memory_integration, MemoryIntegration)
                else self.memory_integration
            )
            if integration is not None:
                memory_entry = integration.store_knowledge_memory(
                    f"{resolved_name}: {resolved_description}",
                    owner_id=owner_id,
                    agent_id=agent_id,
                    source="knowledge_promotion",
                )

        updated_item = self.unknown_questions.mark_approved(
            item["id"],
            promoted_topic=resolved_name,
        )

        return {
            "status": "promoted",
            "topic_name": resolved_name,
            "question_record": updated_item,
            "memory_entry_id": memory_entry["id"] if memory_entry else None,
            "connected_relationships": connected_relationships,
        }

    def reject_candidate(self, question_or_id, *, owner_id, reason=""):
        if (
            not isinstance(owner_id, int)
            or isinstance(owner_id, bool)
            or owner_id <= 0
        ):
            raise ValueError("A valid authenticated owner_id is required.")
        updated = self.unknown_questions.mark_rejected(
            question_or_id,
            reason=reason,
        )
        if updated is None:
            raise KeyError(f"Unknown question candidate not found: {question_or_id}")
        return updated
