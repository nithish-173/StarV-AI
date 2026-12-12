import json
import os
import re
import tempfile
from pathlib import Path


class KnowledgeGraph:

    _DOMAIN_HUB_CUES = (
        ("Programming Language", ("python", "java", "javascript", "c++", "compiler", "bytecode", "jvm", "code", "programming")),
        ("Computer Hardware", ("cpu", "ram", "memory", "storage", "processor", "gpu", "registers", "clock speed", "input", "output")),
        ("Operating Software", ("operating system", "utility software", "application software", "kernel", "os")),
        ("Tamil Language", ("tamil", "uyir", "mei", "uyirmei", "தமிழ்", "உயிர்", "மெய்")),
        ("Science & Medicine", ("physics", "chemistry", "biology", "quantum", "penicillin", "medicine", "photosynthesis", "planet", "sun", "energy", "atom")),
        ("Artificial Intelligence", ("ai", "llm", "gemini", "vertex ai", "neural", "starv", "transformer", "machine learning")),
    )

    def __init__(self, graph_file=None):
        self.graph_file = (
            Path(graph_file)
            if graph_file is not None
            else Path(__file__).resolve().parent / "knowledge_graph.json"
        )

        self.graph = self._load()

    def reload(self):
        """Reload knowledge graph from disk."""
        self.graph = self._load()
        return self.graph

    def _load(self):
        if not self.graph_file.exists():
            return {
                "nodes": [],
                "relationships": []
            }

        try:
            with open(
                self.graph_file,
                "r",
                encoding="utf-8"
            ) as file:
                return json.load(file)

        except (json.JSONDecodeError, OSError):
            return {
                "nodes": [],
                "relationships": []
            }

    def _save(self):
        self.graph_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".kg_",
            suffix=".tmp",
            dir=str(self.graph_file.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                json.dump(
                    self.graph,
                    file,
                    indent=4,
                    ensure_ascii=False
                )
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(tmp_path, self.graph_file)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def connect_topic_concepts(self, topic_name, description="", *, node_type="concept", existing_topics=None):
        """Register topic_name in the graph and link it to related concepts & domain hubs."""
        clean_name = str(topic_name or "").strip()
        if not clean_name:
            return {"node": None, "relationships": []}

        node = self.add_node(clean_name, node_type=node_type)
        created_rels = []
        haystack = f"{clean_name} {description}".lower()

        # Connect to domain hub concepts cleanly.
        for hub_name, cues in self._DOMAIN_HUB_CUES:
            if hub_name.lower() == clean_name.lower():
                continue
            if any(
                re.search(rf"(?<![a-z0-9\u0b80-\u0bff]){re.escape(cue)}(?![a-z0-9\u0b80-\u0bff])", haystack)
                for cue in cues
            ):
                self.add_node(hub_name, node_type="domain")
                created_rels.append(self.add_relationship(clean_name, "belongs_to", hub_name))

        # Connect across existing graph nodes & known topics mentioned in description.
        candidate_names = {
            str(n.get("name", "")).strip()
            for n in self.graph.get("nodes", [])
            if str(n.get("name", "")).strip()
        }
        if existing_topics:
            candidate_names.update(
                str(t).strip() for t in existing_topics if str(t).strip()
            )

        for other in sorted(candidate_names):
            if other.lower() == clean_name.lower() or len(other) < 2:
                continue
            if re.search(rf"(?<![a-z0-9\u0b80-\u0bff]){re.escape(other.lower())}(?![a-z0-9\u0b80-\u0bff])", haystack):
                self.add_node(other, node_type="concept")
                created_rels.append(self.add_relationship(clean_name, "related_to", other))

        return {"node": node, "relationships": created_rels}

    def sync_from_knowledge(self, knowledge_dict):
        """Ensure every topic in knowledge_dict has nodes and concept links in the graph."""
        if not isinstance(knowledge_dict, dict):
            return 0
        topic_names = [k for k, v in knowledge_dict.items() if isinstance(v, dict)]
        count = 0
        for name in topic_names:
            desc = str(knowledge_dict[name].get("description", ""))
            self.connect_topic_concepts(name, desc, existing_topics=topic_names)
            count += 1
        return count

    def add_node(self, name, node_type="concept"):
        for node in self.graph["nodes"]:
            if node["name"].lower() == name.lower():
                return node

        node = {
            "id": len(self.graph["nodes"]) + 1,
            "name": name,
            "type": node_type
        }

        self.graph["nodes"].append(node)
        self._save()

        return node

    def add_relationship(
        self,
        source,
        relation,
        target
    ):
        relationship = {
            "source": source,
            "relation": relation,
            "target": target
        }

        if relationship not in self.graph["relationships"]:
            self.graph["relationships"].append(
                relationship
            )
            self._save()

        return relationship

    def get_node(self, name):
        for node in self.graph["nodes"]:
            if node["name"].lower() == name.lower():
                return node

        return None

    def get_relationships(self, name):
        name = name.lower()

        return [
            relationship
            for relationship in self.graph["relationships"]
            if (
                relationship["source"].lower() == name
                or relationship["target"].lower() == name
            )
        ]

    def search(self, query):
        import re

        cleaned_query = str(query or "").strip().lower()
        if not cleaned_query:
            return {"nodes": [], "relationships": []}

        stop_words = {
            "what", "is", "are", "the", "a", "an", "of", "to", "in",
            "on", "for", "how", "why", "does", "do", "can", "tell",
            "me", "about", "explain", "compare", "difference",
            "between", "vs", "versus", "and", "or",
        }
        raw_tokens = re.findall(r"[a-z0-9\u0b80-\u0bff+#.-]+", cleaned_query)
        terms = [t for t in raw_tokens if t not in stop_words]
        if not terms:
            terms = [cleaned_query]

        def _matches(text):
            lowered = str(text or "").lower()
            if re.search(rf"(?<![a-z0-9\u0b80-\u0bff]){re.escape(cleaned_query)}(?![a-z0-9\u0b80-\u0bff])", lowered):
                return True
            return any(
                re.search(rf"(?<![a-z0-9\u0b80-\u0bff]){re.escape(term)}(?![a-z0-9\u0b80-\u0bff])", lowered)
                for term in terms
            )

        nodes = [
            node
            for node in self.graph["nodes"]
            if _matches(node.get("name", ""))
        ]

        relationships = [
            relationship
            for relationship in self.graph["relationships"]
            if (
                _matches(relationship.get("source", ""))
                or _matches(relationship.get("relation", ""))
                or _matches(relationship.get("target", ""))
            )
        ]

        return {
            "nodes": nodes,
            "relationships": relationships
        }

    def get_graph(self):
        return self.graph