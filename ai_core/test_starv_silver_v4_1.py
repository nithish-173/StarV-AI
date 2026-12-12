import json
import unittest
from pathlib import Path

import torch

from ai_core.inference import (
    MODEL_PATH,
    SILVER_V4_1_MODEL_PATH,
    SILVER_V4_1_TOKENIZER_PATH,
    SILVER_V4_TOKENIZER_PATH,
    TOKENIZER_PATH,
    InferenceEngine,
)
from ai_core.starv_silver_v4_1 import StarVSilver3LLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SILVER_V4_1_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_1_pretrain.jsonl"
SILVER_V4_1_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1_pretrained.pt"
SILVER_V4_1_TRAIN_CONV_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_1_conv_train.jsonl"
SILVER_V4_1_HELDOUT_CONV_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_1_heldout.jsonl"


class StarVSilver3V41Tests(unittest.TestCase):
    def test_silver3_250k_tokenizer_preserves_v4_and_covers_multidomain_terms(self):
        self.assertTrue(SILVER_V4_1_TOKENIZER_PATH.exists())
        v4_tok = StarVWordIDTokenizer.load(SILVER_V4_TOKENIZER_PATH)
        v41_tok = StarVWordIDTokenizer.load(SILVER_V4_1_TOKENIZER_PATH)

        self.assertEqual(len(v4_tok.vocab), 150000)
        self.assertEqual(len(v41_tok.vocab), 250000)
        self.assertEqual(len(v41_tok.reverse_vocab), 250000)

        for tok, idx in v4_tok.vocab.items():
            self.assertEqual(v41_tok.vocab.get(tok), idx)

        unk_id = v41_tok.vocab["<UNK>"]
        sample = (
            "வணக்கம் தமிழ் கணினி அறிவியல் Vanakkam Python JetpackCompose "
            "VertexAI Spanner FastAPI photosynthesis"
        )
        ids = v41_tok.encode(sample, add_bos=True, add_eos=True)
        self.assertNotIn(unk_id, ids)
        decoded = v41_tok.decode(ids)
        for term in ("தமிழ்", "Vanakkam", "Python", "VertexAI", "photosynthesis"):
            self.assertIn(term, decoded)

    def test_pretrain_corpus_covers_all_250k_non_special_word_ids(self):
        self.assertTrue(SILVER_V4_1_PRETRAIN_CORPUS_PATH.exists())
        v41_tok = StarVWordIDTokenizer.load(SILVER_V4_1_TOKENIZER_PATH)
        covered = set()
        with SILVER_V4_1_PRETRAIN_CORPUS_PATH.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                d = json.loads(line)
                txt = f"{d['topic']}: {d['text']}" if d.get("topic") else str(d.get("text", ""))
                covered.update(v41_tok.encode(txt, add_bos=False, add_eos=False))

        non_special_ids = {
            tid for tok, tid in v41_tok.vocab.items()
            if tok not in v41_tok.special_tokens
        }
        self.assertEqual(len(non_special_ids), 249992)
        self.assertEqual(len(non_special_ids - covered), 0)

    def test_silver3_checkpoints_and_inference_engine_v4_1_loading(self):
        self.assertTrue(SILVER_V4_1_PRETRAINED_PATH.exists())
        self.assertTrue(SILVER_V4_1_MODEL_PATH.exists())

        ckpt = torch.load(SILVER_V4_1_MODEL_PATH, map_location="cpu", weights_only=True)
        self.assertEqual(ckpt["version"], "v4.1")
        self.assertEqual(ckpt["version_name"], "Starv Silver-3")
        self.assertEqual(ckpt["vocab_size"], 250000)

        self.assertEqual(Path(MODEL_PATH).name, "starv_llm_v2.pt")
        self.assertEqual(Path(TOKENIZER_PATH).name, "starv_llm_v2_tokenizer.json")
        v2_engine = InferenceEngine()
        self.assertEqual(v2_engine.model_path.name, "starv_llm_v2.pt")

        v41_engine = InferenceEngine(version="silver-3")
        self.assertEqual(v41_engine.version, "v4.1")
        self.assertEqual(v41_engine.version_name, "Starv Silver-3")
        self.assertIsInstance(v41_engine.model, StarVSilver3LLM)
        self.assertEqual(v41_engine.config.vocab_size, 250000)
        self.assertIs(v41_engine.model.lm_head.weight, v41_engine.model.token_embedding.weight)

        reply_id = v41_engine.generate("Which model version are you?", max_new_tokens=50, temperature=0.0)
        self.assertIn("Starv Silver", reply_id)
        self.assertIn("250", reply_id)

        reply_ta = v41_engine.generate("வணக்கம்! நீங்கள் யார்?", max_new_tokens=50, temperature=0.0)
        self.assertTrue(any("\u0B80" <= ch <= "\u0BFF" for ch in reply_ta), f"Expected Tamil reply, got: {reply_ta!r}")

        reply_tg = v41_engine.generate("Vanakkam! Epdi irukinga?", max_new_tokens=50, temperature=0.0)
        self.assertTrue("Vanakkam" in reply_tg or "nandri" in reply_tg, f"Expected Tanglish reply, got: {reply_tg!r}")

        reply_code = v41_engine.generate("Compare C, C++, Python, and Java briefly.", max_new_tokens=50, temperature=0.0)
        self.assertIn("Python", reply_code)

        for reply in (reply_id, reply_ta, reply_tg, reply_code):
            self.assertTrue(len(reply.strip()) > 0)
            for forbidden in ("<UNK>", "<EOS>", "<PAD>", "<USER>"):
                self.assertNotIn(forbidden, reply)

    def test_heldout_zero_overlap(self):
        self.assertTrue(SILVER_V4_1_TRAIN_CONV_PATH.exists())
        self.assertTrue(SILVER_V4_1_HELDOUT_CONV_PATH.exists())

        def _norms(path):
            out = set()
            with path.open("r", encoding="utf-8") as h:
                for line in h:
                    if line.strip():
                        p = json.loads(line)["prompt"]
                        out.add(" ".join(p.lower().split()))
            return out

        self.assertEqual(len(_norms(SILVER_V4_1_TRAIN_CONV_PATH) & _norms(SILVER_V4_1_HELDOUT_CONV_PATH)), 0)


if __name__ == "__main__":
    unittest.main()
