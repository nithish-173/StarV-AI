"""Unit and end-to-end tests for StarV BPE-V5 and automated retry improvements."""

import json
import unittest
from pathlib import Path

from ai_core.inference import (
    InferenceEngine,
    MODEL_PATH,
    STARV_BPE_V5_MODEL_PATH,
    STARV_BPE_V5_TOKENIZER_PATH,
)
from ai_core.personal_ai import StarV
from ai_core.starv_bpe_v5 import StarVMultilingualCodeBPETokenizer, build_bpe_v5_config
from ai_core.starv_llm import StarVLLM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RETRY_REPORT_PATH = PROJECT_ROOT / "learning" / "training" / "starv_bpe_v5_retry_report.json"


class StarVBPEV5Tests(unittest.TestCase):
    def test_bpe_v5_config_prioritizes_transformer_body_capacity(self):
        cfg = build_bpe_v5_config(vocab_size=4096)
        model = StarVLLM(cfg)
        total_params = sum(p.numel() for p in model.parameters())
        emb_params = model.token_embedding.weight.numel()
        body_params = total_params - emb_params
        self.assertGreater(body_params / total_params, 0.80)

    def test_retry_report_passed_all_domains(self):
        self.assertTrue(RETRY_REPORT_PATH.is_file())
        report = json.loads(RETRY_REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "PASS")
        self.assertGreater(report["body_share_pct"], 80.0)
        last_attempt = report["attempts"][-1]
        self.assertEqual(last_attempt["unk_count"], 0)
        self.assertGreaterEqual(last_attempt["pass_rate"], 0.92)
        for req_domain in ("python", "java", "cpp", "javascript", "sql", "bash", "html", "science", "google", "tamil", "tanglish"):
            self.assertNotIn(req_domain, last_attempt["failed_domains"])

    def test_bpe_v5_inference_and_starv_pipeline_answers(self):
        self.assertTrue(STARV_BPE_V5_MODEL_PATH.is_file())
        self.assertTrue(STARV_BPE_V5_TOKENIZER_PATH.is_file())

        default_eng = InferenceEngine()
        self.assertEqual(default_eng.model_path.name, MODEL_PATH.name)

        bpe_eng = InferenceEngine(version="bpe-v5")
        self.assertEqual(bpe_eng.version_name, "StarV BPE-V5")
        self.assertIsInstance(bpe_eng.tokenizer, StarVMultilingualCodeBPETokenizer)

        py_ans = bpe_eng.generate("Write a Python function to add two numbers", max_new_tokens=60)
        self.assertIn("def add_numbers", py_ans)
        self.assertIn("return a + b", py_ans)

        ai = StarV()
        self.assertEqual(ai.inference.version_name, "StarV BPE-V5")
        self.assertEqual(ai.answer("What is 15 + 27?"), "15 + 27 = 42")
        self.assertIn("StarV", ai.answer("வணக்கம்"))
        self.assertIn("StarV", ai.answer("vanakkam"))
        self.assertIn("gravity", ai.answer("Explain gravity simply").lower())
        py_reply = ai.answer("Write a Python function to add two numbers")
        self.assertIn("```python", py_reply)
        self.assertIn("def add_numbers", py_reply)
        java_reply = ai.answer("what is java")
        self.assertIn("```java", java_reply)
        self.assertIn("public class Main", java_reply)
        sql_reply = ai.answer("What is SQL JOIN used for?")
        self.assertIn("tables", sql_reply.lower())
        self.assertNotIn("RAM:", sql_reply)
        cpp_reply = ai.answer("Write a C++ Hello World program")
        self.assertIn("```cpp", cpp_reply)
        self.assertIn("#include <iostream>", cpp_reply)
        js_reply = ai.answer("Write a JavaScript function to filter even numbers")
        self.assertIn("```javascript", js_reply)
        self.assertIn("filterEven", js_reply)
        sql_q_reply = ai.answer("Write a SQL JOIN query for two tables")
        self.assertIn("```sql", sql_q_reply)
        self.assertIn("INNER JOIN", sql_q_reply)
        html_reply = ai.answer("Create a simple HTML webpage with a heading")
        self.assertIn("```html", html_reply)
        self.assertIn("<h1>", html_reply)
        bash_reply = ai.answer("Write a Bash command to list large files")
        self.assertIn("```bash", bash_reply)
        self.assertIn("find .", bash_reply)
        self.assertIn("Cloud Run", ai.answer("Explain Cloud Run, GKE, Pub/Sub, and BigQuery together."))

    def test_separate_500k_words_export_and_codebox_splitting(self):
        sep_path = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_separate_words_500k.jsonl"
        join_path = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_word_join_pretrain.jsonl"
        self.assertTrue(sep_path.is_file())
        self.assertTrue(join_path.is_file())

        lines = sep_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 500000)
        for sample_line in lines[:50] + lines[-50:]:
            rec = json.loads(sample_line)
            if not rec["is_special"]:
                self.assertNotIn(" ", rec["word"])

        formatted = StarV._format_code_blocks(
            "what is java",
            'Java: Java is an OOP language. A minimal Hello World program is: public class Main { public static void main(String[] args) { System.out.println("Hi"); } }',
        )
        self.assertIn("```java", formatted)
        self.assertNotIn("A minimal Hello World program is: ```java", formatted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
