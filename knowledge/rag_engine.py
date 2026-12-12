from agent.memory_integration import MemoryIntegration
from knowledge.knowledge_retriever import KnowledgeRetriever
from memory.memory_manager import MemoryManager


class RAGEngine:
    """
    ACL-safe retrieval engine combining curated knowledge and scoped memory.

    Memory recall strictly requires validated owner_id and agent_id via
    MemoryIntegration (fail-closed when identity is missing).
    """

    def __init__(
        self,
        knowledge=None,
        memory_integration=None,
        memory_dir=None,
    ):
        self.knowledge = (
            knowledge if knowledge is not None else KnowledgeRetriever()
        )
        self.memory_integration = (
            memory_integration
            if memory_integration is not None
            else MemoryIntegration(memory_dir=memory_dir)
        )
        self.memory = self.memory_integration.memory

    def retrieve_knowledge(self, query):
        return self.knowledge.search(query)

    def retrieve_memory(
        self,
        query,
        *,
        owner_id=None,
        agent_id=None,
        domain_category=None,
    ):
        if (
            not self.memory_integration._valid_owner_id(owner_id)
            or not self.memory_integration._valid_agent_id(agent_id)
        ):
            return []

        results = []

        for memory_type in MemoryManager.MEMORY_TYPES:
            matches = self.memory_integration.recall(
                memory_type,
                query,
                owner_id=owner_id,
                agent_id=agent_id,
                domain_category=domain_category,
            )

            if matches:
                results.extend(
                    {
                        "memory_type": memory_type,
                        "entry": entry,
                    }
                    for entry in matches
                )

        return results

    def retrieve(
        self,
        query,
        *,
        owner_id=None,
        agent_id=None,
        domain_category=None,
    ):
        return {
            "query": query,
            "knowledge": self.retrieve_knowledge(query),
            "memory": self.retrieve_memory(
                query,
                owner_id=owner_id,
                agent_id=agent_id,
                domain_category=domain_category,
            ),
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
        }
