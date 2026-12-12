from agent.memory_integration import MemoryIntegration


class LearningMemory:
    """
    Owner-scoped learning memory.

    Production memory access is handled exclusively through
    MemoryIntegration. Tests can inject an isolated integration.
    """

    def __init__(
        self,
        owner_id,
        agent_id,
        memory_integration=None,
    ):
        if (
            not isinstance(owner_id, int)
            or isinstance(owner_id, bool)
            or owner_id <= 0
        ):
            raise ValueError("A valid owner_id is required.")

        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("A valid agent_id is required.")

        self.owner_id = owner_id
        self.agent_id = agent_id.strip()

        self.memory = (
            memory_integration
            if memory_integration is not None
            else MemoryIntegration()
        )

    def record_lesson(self, lesson_name, subject, level):
        fact = {
            "lesson": lesson_name,
            "subject": subject,
            "level": level,
        }

        return self.memory.store_fact(
            fact=fact,
            owner_id=self.owner_id,
            agent_id=self.agent_id,
        )

    def record_mastery(self, lesson_name, score):
        fact = {
            "lesson": lesson_name,
            "score": score,
            "mastery": True,
        }

        return self.memory.store_fact(
            fact=fact,
            owner_id=self.owner_id,
            agent_id=self.agent_id,
        )

    def record_learning_attempt(self, lesson_name, score, passed):
        request = {
            "lesson": lesson_name,
            "type": "learning_attempt",
        }

        result = {
            "score": score,
            "passed": passed,
        }

        return self.memory.record_episode(
            request=request,
            result=result,
            owner_id=self.owner_id,
            agent_id=self.agent_id,
        )

    def get_learned_lessons(self):
        return self.memory.recall(
            memory_type="semantic",
            query="",
            owner_id=self.owner_id,
            agent_id=self.agent_id,
        )

    def search_learned(self, query):
        if not isinstance(query, str) or not query.strip():
            return []

        return self.memory.recall(
            memory_type="semantic",
            query=query.strip(),
            owner_id=self.owner_id,
            agent_id=self.agent_id,
        )
