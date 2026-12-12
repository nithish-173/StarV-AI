import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from ai_core.personal_ai import PersonalAI
from knowledge.knowledge_graph import KnowledgeGraph
from learning.knowledge_promotion import KnowledgePromotionManager
from learning.unknown_question_manager import UnknownQuestionManager
from web import api_server


class WorkstreamsRegressionTests(unittest.TestCase):
    """End-to-end regression tests for Work 1-10 runtime & wiring fixes."""

    def test_knowledge_graph_uses_word_boundaries_for_ram_and_python(self):
        graph = KnowledgeGraph()
        ram_hits = graph.search("RAM")
        ram_node_names = {n.get("name") for n in ram_hits["nodes"]}
        self.assertNotIn("Programming Language", ram_node_names)

        pro_hits = graph.search("PRO")
        self.assertEqual(pro_hits["nodes"], [])
        self.assertEqual(pro_hits["relationships"], [])

        python_hits = graph.search("What is Python?")
        self.assertTrue(len(python_hits["relationships"]) >= 2)

    def test_personal_ai_ram_compare_and_malformed_model_guard(self):
        with tempfile.TemporaryDirectory(prefix="starv_work12_") as tmp_dir:
            ai = PersonalAI()
            ai.unknown_questions = UnknownQuestionManager(
                queue_file=Path(tmp_dir) / "unknown_queue.json"
            )

            ram_answer = ai.answer("What is RAM?")
            self.assertIn("Random Access Memory", ram_answer)
            self.assertNotIn("Programming Language", ram_answer)

            py_answer = ai.answer("What is Python?")
            self.assertIn("Programming Language", py_answer)

            compare_answer = ai.answer("Compare CPU and GPU")
            self.assertIn("Central Processing Unit", compare_answer)
            self.assertIn("GPU", compare_answer)
            self.assertIn("learning queue", compare_answer)

            with (
                patch.object(ai.permissions, "is_allowed", return_value=False),
                patch.object(
                    ai.inference,
                    "generate",
                    return_value="InDM)DM)t, Speaker is a web prior sessioned.",
                ),
            ):
                fallback = ai.answer("What is quantum entanglement?")
            self.assertIn("learning queue", fallback)
            queued = [q["question"] for q in ai.unknown_questions.list_questions()]
            self.assertIn("Compare CPU and GPU", queued)
            self.assertIn("What is quantum entanglement?", queued)

    def test_silver3_identity_tamil_literacy_and_unknown_thinking_pipeline(self):
        from web_research.evidence import EvidenceRecord

        with tempfile.TemporaryDirectory(prefix="starv_silver3_flow_") as tmp_dir:
            root = Path(tmp_dir)
            ai = PersonalAI()
            ai.unknown_questions = UnknownQuestionManager(queue_file=root / "uq.json")
            ai.unknown_thinking.unknown_questions = ai.unknown_questions

            from ai_core.inference import SILVER_V4_2_MODEL_PATH, STARV_BPE_V5_MODEL_PATH
            if STARV_BPE_V5_MODEL_PATH.is_file():
                expected_name = "StarV BPE-V5"
                expected_tag = "BPE-V5"
            elif SILVER_V4_2_MODEL_PATH.is_file():
                expected_name = "Starv Silver-4"
                expected_tag = "Silver-4"
            else:
                expected_name = "Starv Silver-3"
                expected_tag = "Silver-3"
            self.assertEqual(ai.inference.version_name, expected_name)

            name_reply = ai.answer("What is your name")
            self.assertIn("StarV", name_reply)
            self.assertIn(expected_tag, name_reply)

            self.assertIn("name", ai.answer("What is my name?").lower())
            with patch.object(ai.memory, "get_memory", return_value=None):
                self.assertIn("remember", ai.answer("What is my name?").lower())
            with patch.object(ai.memory, "get_memory", return_value="Alice"):
                self.assertIn("Alice", ai.answer("What is my name?"))
            self.assertIn(expected_tag, ai.answer("How is today"))
            self.assertIn(expected_tag, ai.answer("What is your problem"))

            tamil_alpha = ai.answer("How many letters are in the Tamil alphabet?")
            self.assertIn("247", tamil_alpha)
            self.assertIn("Uyir", tamil_alpha)

            java_typo = ai.answer("Create a Hello worldjava program")
            self.assertIn("public class Main", java_typo)

            know_reply = ai.answer("what is knowledge")
            self.assertIn("Knowledge", know_reply)

            known_calls = []
            with patch.object(ai.web_research, "collect", side_effect=lambda q: known_calls.append(q) or []):
                _ = ai.answer("What is Java?")
                _ = ai.answer("What is quantum entanglement? don't search")
            self.assertEqual(known_calls, [])

            from knowledge.knowledge_retriever import KnowledgeRetriever

            learned_kb = root / "knowledge.json"
            learned_kb.write_text(json.dumps(ai.knowledge.knowledge, ensure_ascii=False), encoding="utf-8")
            learned_graph = root / "knowledge_graph.json"
            learned_graph.write_text(json.dumps(ai.rag_graph.graph.graph, ensure_ascii=False), encoding="utf-8")
            ai.knowledge = KnowledgeRetriever(knowledge_file=learned_kb)
            ai.rag_graph.rag.knowledge = ai.knowledge
            ai.rag_graph.graph = KnowledgeGraph(graph_file=learned_graph)
            ai.reload_knowledge()

            fake_rec = EvidenceRecord(
                query="quantum entanglement",
                search_title="Quantum entanglement",
                source_url="https://en.wikipedia.org/wiki/Quantum_entanglement",
                final_url="https://en.wikipedia.org/wiki/Quantum_entanglement",
                search_snippet="Quantum entanglement occurs when particles share correlated quantum states.",
                page_title="Quantum entanglement",
                page_text=(
                    "Quantum entanglement is a phenomenon in quantum mechanics where linked particles "
                    "share non-classical correlations regardless of separation distance."
                ),
                status_code=200,
                content_type="text/html",
            )
            with (
                patch.object(ai.permissions, "is_allowed", return_value=True),
                patch.object(ai.inference, "generate", return_value="Spin correlation states behave weirdly."),
                patch.object(ai.web_research, "collect", return_value=[fake_rec]) as mock_collect,
            ):
                researched = ai.answer("What is quantum entanglement?")
            self.assertGreaterEqual(mock_collect.call_count, 1)
            self.assertIn("quantum mechanics", researched.lower())
            self.assertIn("[1]", researched)
            resolved_entry = ai.unknown_questions.get_question("What is quantum entanglement?")
            self.assertIsNotNone(resolved_entry)
            self.assertEqual(resolved_entry["status"], "RESEARCHED")

            # Verify researched fact was stored in knowledge AND connected in KnowledgeGraph,
            # so asking again uses local connected knowledge with zero web calls!
            with patch.object(ai.web_research, "collect", side_effect=AssertionError("Should answer from newly stored knowledge")):
                cached_answer = ai.answer("What is quantum entanglement?")
            self.assertIn("Quantum entanglement", cached_answer)
            self.assertIn("Science & Medicine", cached_answer)

    def test_knowledge_promotion_preserves_dict_knowledge_format(self):
        with tempfile.TemporaryDirectory(prefix="starv_promo_") as tmp_dir:
            root = Path(tmp_dir)
            knowledge_file = root / "knowledge.json"
            knowledge_file.write_text(
                json.dumps({"CPU": {"description": "Central Processing Unit.", "examples": []}}),
                encoding="utf-8",
            )
            uq = UnknownQuestionManager(queue_file=root / "uq.json")
            item = uq.add_question("What is GPU?")
            uq.mark_researched(item["id"], "Graphics Processing Unit.")
            promo = KnowledgePromotionManager(
                unknown_questions=uq,
                knowledge_file=knowledge_file,
            )
            result = promo.approve_and_promote(
                item["id"],
                owner_id=1,
                topic_name="GPU",
                store_in_knowledge_memory=False,
            )
            self.assertEqual(result["status"], "promoted")
            saved = json.loads(knowledge_file.read_text(encoding="utf-8"))
            self.assertIn("CPU", saved)
            self.assertIn("GPU", saved)

    def test_api_chat_and_identity_verifier_end_to_end(self):
        verifier = api_server.jarvis_orchestrator.memory_integration.identity_verifier
        self.assertTrue(callable(verifier))
        with patch.object(api_server, "get_user_by_id", return_value={"id": 11}):
            self.assertTrue(verifier(11, "legacy_owner_review"))
        with patch.object(api_server, "get_user_by_id", return_value=None):
            self.assertFalse(verifier(999, "legacy_owner_review"))

        client = TestClient(api_server.app)
        resp = client.post("/api/chat", json={"message": "What is RAM?", "history": []})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Random Access Memory", resp.json()["answer"])
        self.assertNotIn("Programming Language", resp.json()["answer"])


if __name__ == "__main__":
    unittest.main()
