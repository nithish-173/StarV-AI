import json
import os
import re
import tempfile
import threading
from pathlib import Path


class KnowledgeRetriever:

    _LOCKS = {}
    _LOCKS_GUARD = threading.Lock()

    def __init__(self, knowledge_file=None):
        self.knowledge_file = (
            Path(knowledge_file)
            if knowledge_file is not None
            else Path(__file__).parent / "knowledge.json"
        )
        self.knowledge = self._load_knowledge()

    def _load_knowledge(self):
        if not self.knowledge_file.exists():
            return {}

        with open(self.knowledge_file, "r", encoding="utf-8") as file:
            loaded = json.load(file)

        if isinstance(loaded, dict) and isinstance(loaded.get("topics"), list):
            normalized = {}
            for item in loaded["topics"]:
                if isinstance(item, dict) and item.get("name"):
                    normalized[str(item["name"])] = {
                        "description": str(item.get("description", "")),
                        "examples": list(item.get("examples", []) or []),
                    }
            return normalized

        return loaded if isinstance(loaded, dict) else {}

    def reload(self):
        """Reload curated and newly learned knowledge from disk."""
        self.knowledge = self._load_knowledge()
        return self.knowledge

    def upsert_concept(self, name, description, examples=None):
        """Atomically persist a learned concept to knowledge_file and refresh RAM."""
        clean_name = str(name or "").strip()
        clean_desc = str(description or "").strip()
        if not clean_name or not clean_desc:
            return None

        clean_examples = [
            str(item).strip()
            for item in (examples or [])
            if isinstance(item, str) and item.strip()
        ]
        key_path = str(self.knowledge_file.resolve())
        with self._LOCKS_GUARD:
            lock = self._LOCKS.setdefault(key_path, threading.RLock())

        with lock:
            self.knowledge_file.parent.mkdir(parents=True, exist_ok=True)
            disk_data = {}
            if self.knowledge_file.exists():
                try:
                    with open(self.knowledge_file, "r", encoding="utf-8") as handle:
                        loaded = json.load(handle)
                        if isinstance(loaded, dict):
                            disk_data = loaded
                except (json.JSONDecodeError, OSError):
                    disk_data = {}

            if isinstance(disk_data.get("topics"), list):
                topics = disk_data["topics"]
                matched = None
                for entry in topics:
                    if isinstance(entry, dict) and str(entry.get("name", "")).strip().lower() == clean_name.lower():
                        matched = entry
                        break
                if matched is not None:
                    matched["description"] = clean_desc
                    existing_ex = list(matched.get("examples", []) or [])
                    for ex in clean_examples:
                        if ex not in existing_ex:
                            existing_ex.append(ex)
                    matched["examples"] = existing_ex
                else:
                    topics.append({
                        "name": clean_name,
                        "description": clean_desc,
                        "examples": clean_examples,
                    })
            else:
                existing_key = next(
                    (k for k in disk_data if str(k).strip().lower() == clean_name.lower()),
                    clean_name,
                )
                prev = disk_data.get(existing_key)
                existing_ex = (
                    list(prev.get("examples", []))
                    if isinstance(prev, dict) and isinstance(prev.get("examples"), list)
                    else []
                )
                for ex in clean_examples:
                    if ex not in existing_ex:
                        existing_ex.append(ex)
                disk_data[existing_key] = {
                    "description": clean_desc,
                    "examples": existing_ex,
                }

            fd, tmp_name = tempfile.mkstemp(
                prefix=".kb_",
                suffix=".tmp",
                dir=str(self.knowledge_file.parent),
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                    json.dump(disk_data, handle, indent=4, ensure_ascii=False)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_path, self.knowledge_file)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

            return self.reload().get(clean_name) or self.knowledge.get(clean_name)

    def get_concept(self, concept_name):
        return self.knowledge.get(concept_name)

    def search(self, query):
        query_words = [
            word
            for word in re.findall(r"[a-z0-9\u0b80-\u0bff_]+", query.lower())
            if word not in {
                "what",
                "is",
                "the",
                "a",
                "an",
                "are",
                "of",
                "and",
                "about",
                "explain",
                "tell",
                "me",
            }
        ]

        results = []

        for concept_name, concept_data in self.knowledge.items():
            if not isinstance(concept_data, dict):
                continue

            searchable_text = " ".join([
                concept_name,
                concept_data.get("description", ""),
                " ".join(concept_data.get("examples", []))
            ]).lower()

            if query_words and all(
                word in searchable_text for word in query_words
            ):
                results.append({
                    "name": concept_name,
                    "description": concept_data.get("description", ""),
                    "examples": concept_data.get("examples", [])
                })

        if not results and query_words:
            q_set = set(query_words)
            for concept_name, concept_data in self.knowledge.items():
                if not isinstance(concept_data, dict):
                    continue
                name_words = set(re.findall(r"[a-z0-9\u0b80-\u0bff_]+", concept_name.lower()))
                if name_words and name_words.issubset(q_set):
                    results.append({
                        "name": concept_name,
                        "description": concept_data.get("description", ""),
                        "examples": concept_data.get("examples", [])
                    })

        return results


if __name__ == "__main__":

    retriever = KnowledgeRetriever()

    print("=== STARV KNOWLEDGE RETRIEVER ===")

    result = retriever.search("What is CPU?")

    print("\nSearch Result:")

    for item in result:
        print(f"\nConcept: {item['name']}")
        print(f"Description: {item['description']}")

    print("\nKNOWLEDGE RETRIEVER: WORKING")