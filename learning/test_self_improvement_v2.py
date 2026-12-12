import json
import tempfile
import unittest
from pathlib import Path

from agent.memory_integration import MemoryIntegration
from knowledge.knowledge_graph import KnowledgeGraph
from knowledge.knowledge_retriever import KnowledgeRetriever
from knowledge.rag_engine import RAGEngine
from knowledge.rag_graph_engine import RAGGraphEngine
from learning.knowledge_promotion import KnowledgePromotionManager
from learning.self_improvement import SelfImprovement
from learning.unknown_question_manager import UnknownQuestionManager


class SelfImprovementV2Tests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="starv_learning_v2_")
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_unknown_question_runtime_queue_filters_noise_and_promotes(self):
        queue_file = self.root / "unknown_queue.json"
        knowledge_file = self.root / "knowledge.json"
        knowledge_file.write_text('{"topics": []}\n', encoding="utf-8")
        memory = MemoryIntegration(memory_dir=self.root / "memory")

        uq = UnknownQuestionManager(queue_file=queue_file)
        # Ignores social greetings & memory phrasing
        self.assertIsNone(uq.add_question("Hello"))
        self.assertIsNone(uq.add_question("remember Hello"))
        self.assertEqual(uq.get_all(), [])

        item = uq.add_question("What is speculative decoding?")
        self.assertIsNotNone(item)
        self.assertEqual(item["status"], "PENDING_RESEARCH")

        researched = uq.mark_researched(
            item["id"],
            "Using a small draft model verified in parallel by a target model.",
            sources=["local-notes"],
            confidence=0.9,
        )
        self.assertEqual(researched["status"], "RESEARCHED")

        promo = KnowledgePromotionManager(
            unknown_questions=uq,
            knowledge_file=knowledge_file,
            memory_integration=memory,
        )
        result = promo.approve_and_promote(
            item["id"],
            owner_id=101,
            agent_id="main_chat",
            topic_name="Speculative Decoding",
        )
        self.assertEqual(result["status"], "promoted")
        self.assertIsNotNone(result["memory_entry_id"])

        saved_k = json.loads(knowledge_file.read_text(encoding="utf-8"))
        self.assertEqual(len(saved_k["topics"]), 1)
        self.assertEqual(saved_k["topics"][0]["name"], "Speculative Decoding")

        recalled = memory.recall(
            "semantic",
            "Speculative Decoding",
            owner_id=101,
            agent_id="main_chat",
            domain_category="knowledge",
        )
        self.assertEqual(len(recalled), 1)
        self.assertEqual(uq.get_question(item["id"])["status"], "APPROVED")

    def test_persistent_self_improvement_reloads_history(self):
        hist_file = self.root / "self_imp.json"
        si1 = SelfImprovement(history_file=hist_file)
        si1.record_result("Topic A", True, score=95, feedback=["Great"])
        si1.record_result("Topic B", False, score=50, feedback=["Review"])

        si2 = SelfImprovement(history_file=hist_file)
        perf = si2.analyze_performance()
        self.assertEqual(perf["total"], 2)
        self.assertEqual(perf["successful"], 1)
        self.assertEqual(perf["failed"], 1)

    def test_rag_engine_enforces_memory_acls_and_fails_closed(self):
        memory = MemoryIntegration(memory_dir=self.root / "rag_mem")
        memory.store_personal_memory(
            "Owner 1 secret GPU benchmark key",
            owner_id=1,
            agent_id="main_chat",
        )
        memory.store_personal_memory(
            "Owner 2 secret GPU benchmark key",
            owner_id=2,
            agent_id="main_chat",
        )

        rag = RAGEngine(
            knowledge=KnowledgeRetriever(),
            memory_integration=memory,
        )
        # Without identity -> fail-closed (no leaked raw memory)
        self.assertEqual(rag.retrieve_memory("secret GPU benchmark"), [])

        # Wrong agent -> denied
        self.assertEqual(
            rag.retrieve_memory("secret GPU benchmark", owner_id=1, agent_id="coding_agent"),
            [],
        )

        # Authorized owner + agent sees only owner 1's entry
        hits = rag.retrieve_memory("secret GPU benchmark", owner_id=1, agent_id="main_chat")
        self.assertEqual(len(hits), 1)
        self.assertIn("Owner 1", hits[0]["entry"]["content"])

        graph_rag = RAGGraphEngine(
            knowledge=KnowledgeRetriever(),
            memory_integration=memory,
            graph=KnowledgeGraph(),
        )
        ctx = graph_rag.build_context("secret GPU", owner_id=1, agent_id="main_chat")
        self.assertEqual(len(ctx["memory"]), 1)

    def test_knowledge_promotion_preserves_top_level_dict_knowledge_format(self):
        queue_file = self.root / "unknown_queue.json"
        knowledge_file = self.root / "knowledge_dict.json"
        knowledge_file.write_text(
            json.dumps({
                "CPU": {
                    "description": "Central Processing Unit.",
                    "examples": [],
                }
            }),
            encoding="utf-8",
        )
        uq = UnknownQuestionManager(queue_file=queue_file)
        item = uq.add_question("What is GPU?")
        uq.mark_researched(item["id"], "Graphics Processing Unit for parallel rendering and compute.")

        promo = KnowledgePromotionManager(unknown_questions=uq, knowledge_file=knowledge_file)
        result = promo.approve_and_promote(
            item["id"],
            owner_id=101,
            topic_name="GPU",
            store_in_knowledge_memory=False,
        )
        self.assertEqual(result["status"], "promoted")
        saved = json.loads(knowledge_file.read_text(encoding="utf-8"))
        self.assertIn("CPU", saved)
        self.assertIn("GPU", saved)
        self.assertIn("Graphics Processing Unit", saved["GPU"]["description"])


if __name__ == "__main__":
    unittest.main()
