import json
from pathlib import Path
import unittest

import torch

from ai_core.inference import (
    MODEL_PATH,
    SILVER_V3_MODEL_PATH,
    SILVER_V3_TOKENIZER_PATH,
    TOKENIZER_PATH,
    InferenceEngine,
)
from ai_core.starv_silver_v3 import StarVSilverConfig, StarVSilverLLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BRAIN_52K_TOK_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k_tokenizer.json"
SILVER_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v3_pretrain.jsonl"
SILVER_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v3_pretrained.pt"
SILVER_TRAIN_CONV_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v3_conv_train.jsonl"
SILVER_HELDOUT_CONV_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v3_heldout.jsonl"


class StarVSilverV3Tests(unittest.TestCase):
    def test_silver_100k_tokenizer_preserves_52k_and_reaches_one_lakh(self):
        self.assertTrue(SILVER_V3_TOKENIZER_PATH.exists())
        base_tok = StarVWordIDTokenizer.load(BRAIN_52K_TOK_PATH)
        silver_tok = StarVWordIDTokenizer.load(SILVER_V3_TOKENIZER_PATH)

        self.assertEqual(len(base_tok.vocab), 52000)
        self.assertEqual(len(silver_tok.vocab), 100000)
        self.assertEqual(len(silver_tok.reverse_vocab), 100000)

        for tok, idx in base_tok.vocab.items():
            self.assertEqual(silver_tok.vocab.get(tok), idx)

        unk_id = silver_tok.vocab["<UNK>"]
        sample = "Which model version are you? Connect algorithm, reliability, and documentation clearly."
        ids = silver_tok.encode(sample, add_bos=True, add_eos=True)
        self.assertNotIn(unk_id, ids)
        decoded = silver_tok.decode(ids)
        self.assertIn("algorithm", decoded)
        self.assertIn("documentation", decoded)

    def test_pretrain_corpus_covers_all_100k_non_special_word_ids(self):
        self.assertTrue(SILVER_PRETRAIN_CORPUS_PATH.exists())
        silver_tok = StarVWordIDTokenizer.load(SILVER_V3_TOKENIZER_PATH)
        covered = set()
        with SILVER_PRETRAIN_CORPUS_PATH.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                d = json.loads(line)
                txt = f"{d['topic']}: {d['text']}" if d.get("topic") else str(d.get("text", ""))
                covered.update(silver_tok.encode(txt, add_bos=False, add_eos=False))

        non_special_ids = {
            tid for tok, tid in silver_tok.vocab.items()
            if tok not in silver_tok.special_tokens
        }
        self.assertEqual(len(non_special_ids), 99992)
        self.assertEqual(len(non_special_ids - covered), 0)

    def test_silver_checkpoints_and_inference_engine_v3_loading(self):
        self.assertTrue(SILVER_PRETRAINED_PATH.exists())
        self.assertTrue(SILVER_V3_MODEL_PATH.exists())

        ckpt = torch.load(SILVER_V3_MODEL_PATH, map_location="cpu", weights_only=True)
        self.assertEqual(ckpt["version"], "v3")
        self.assertEqual(ckpt["version_name"], "Starv Silver")
        self.assertEqual(ckpt["vocab_size"], 100000)

        # Default InferenceEngine remains V2 while version="v3" / "silver" loads Starv Silver
        self.assertEqual(Path(MODEL_PATH).name, "starv_llm_v2.pt")
        self.assertEqual(Path(TOKENIZER_PATH).name, "starv_llm_v2_tokenizer.json")
        v2_engine = InferenceEngine()
        self.assertEqual(v2_engine.model_path.name, "starv_llm_v2.pt")

        v3_engine = InferenceEngine(version="silver")
        self.assertEqual(v3_engine.version, "v3")
        self.assertEqual(v3_engine.version_name, "Starv Silver")
        self.assertIsInstance(v3_engine.model, StarVSilverLLM)
        self.assertEqual(v3_engine.config.vocab_size, 100000)
        self.assertIs(v3_engine.model.lm_head.weight, v3_engine.model.token_embedding.weight)

        reply = v3_engine.generate("Which model version are you?", max_new_tokens=36, temperature=0.0)
        self.assertTrue(len(reply.strip()) > 0)
        for forbidden in ("<UNK>", "<EOS>", "<PAD>", "<USER>"):
            self.assertNotIn(forbidden, reply)

    def test_heldout_zero_overlap(self):
        self.assertTrue(SILVER_TRAIN_CONV_PATH.exists())
        self.assertTrue(SILVER_HELDOUT_CONV_PATH.exists())

        def _norms(path):
            out = set()
            with path.open("r", encoding="utf-8") as h:
                for line in h:
                    if line.strip():
                        p = json.loads(line)["prompt"]
                        out.add(" ".join(p.strip().lower().split()))
            return out

        self.assertEqual(len(_norms(SILVER_TRAIN_CONV_PATH) & _norms(SILVER_HELDOUT_CONV_PATH)), 0)


if __name__ == "__main__":
    unittest.main()
