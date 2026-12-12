from knowledge.knowledge_graph import KnowledgeGraph
from knowledge.rag_engine import RAGEngine


class RAGGraphEngine:
    """Combines ACL-safe RAGEngine retrieval with KnowledgeGraph concepts."""

    def __init__(
        self,
        knowledge=None,
        memory_integration=None,
        memory_dir=None,
        graph=None,
    ):
        self.rag = RAGEngine(
            knowledge=knowledge,
            memory_integration=memory_integration,
            memory_dir=memory_dir,
        )
        self.graph = graph if graph is not None else KnowledgeGraph()

    def reload(self):
        """Reload both the underlying knowledge retriever and knowledge graph."""
        if hasattr(self.rag.knowledge, "reload"):
            self.rag.knowledge.reload()
        if hasattr(self.graph, "reload"):
            self.graph.reload()

    def format_connected_context(self, query, *, owner_id=None, agent_id=None):
        """Build a concise text summary uniting knowledge, ACL-checked memory, and graph edges."""
        ctx = self.build_context(query, owner_id=owner_id, agent_id=agent_id)
        parts = []
        for item in ctx.get("knowledge", [])[:2]:
            name = str(item.get("name", "")).strip()
            desc = str(item.get("description", "")).strip()
            if name and desc:
                parts.append(f"{name}: {desc}")
        rels = ctx.get("graph_relationships", [])[:4]
        if rels:
            parts.append(
                "Connected concepts: "
                + "; ".join(f"{r['source']} {r['relation']} {r['target']}" for r in rels)
            )
        return "\n".join(parts)

    def retrieve(
        self,
        query,
        *,
        owner_id=None,
        agent_id=None,
        domain_category=None,
    ):
        rag_result = self.rag.retrieve(
            query,
            owner_id=owner_id,
            agent_id=agent_id,
            domain_category=domain_category,
        )
        graph_result = self.graph.search(query)

        return {
            "query": query,
            "knowledge": rag_result["knowledge"],
            "memory": rag_result["memory"],
            "graph": graph_result,
        }

    def build_context(
        self,
        query,
        *,
        owner_id=None,
        agent_id=None,
        domain_category=None,
    ):
        result = self.retrieve(
            query,
            owner_id=owner_id,
            agent_id=agent_id,
            domain_category=domain_category,
        )

        return {
            "query": query,
            "knowledge": result["knowledge"],
            "memory": result["memory"],
            "graph_nodes": result["graph"]["nodes"],
            "graph_relationships": result["graph"]["relationships"],
        }
