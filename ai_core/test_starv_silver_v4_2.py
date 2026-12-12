import json
import unittest
from pathlib import Path

import torch

from ai_core.inference import (
    MODEL_PATH,
    SILVER_V4_1_TOKENIZER_PATH,
    SILVER_V4_2_MODEL_PATH,
    SILVER_V4_2_TOKENIZER_PATH,
    TOKENIZER_PATH,
    InferenceEngine,
)
from ai_core.starv_silver_v4_2 import StarVSilver4Config, StarVSilver4LLM
from ai_core.word_id_tokenizer import StarVWordIDTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SILVER_V4_2_PRETRAIN_CORPUS_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_pretrain.jsonl"
SILVER_V4_2_PRETRAINED_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2_pretrained.pt"
SILVER_V4_2_TRAIN_CONV_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_conv_train.jsonl"
SILVER_V4_2_HELDOUT_CONV_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_silver_v4_2_heldout.jsonl"


class StarVSilver4V42Tests(unittest.TestCase):
    def test_silver4_500k_tokenizer_preserves_v4_1_and_covers_multidomain_terms(self):
        self.assertTrue(SILVER_V4_2_TOKENIZER_PATH.exists())
        v41_tok = StarVWordIDTokenizer.load(SILVER_V4_1_TOKENIZER_PATH)
        v42_tok = StarVWordIDTokenizer.load(SILVER_V4_2_TOKENIZER_PATH)

        self.assertEqual(len(v41_tok.vocab), 250000)
        self.assertEqual(len(v42_tok.vocab), 500000)
        self.assertEqual(len(v42_tok.reverse_vocab), 500000)

        for tok, idx in v41_tok.vocab.items():
            self.assertEqual(v42_tok.vocab.get(tok), idx)

        unk_id = v42_tok.vocab["<UNK>"]
        sample = (
            "வணக்கம் தமிழ் எழுத்துக்கள் Vanakkam Python Kubernetes VertexAI "
            "Firestore WebGPU deduplicate"
        )
        ids = v42_tok.encode(sample, add_bos=True, add_eos=True)
        self.assertNotIn(unk_id, ids)
        decoded = v42_tok.decode(ids)
        for term in ("தமிழ்", "Vanakkam", "Python", "Kubernetes", "Firestore"):
            self.assertIn(term, decoded)

    def test_pretrain_corpus_covers_all_500k_non_special_word_ids(self):
        self.assertTrue(SILVER_V4_2_PRETRAIN_CORPUS_PATH.exists())
        v42_tok = StarVWordIDTokenizer.load(SILVER_V4_2_TOKENIZER_PATH)
        covered = set()
        with SILVER_V4_2_PRETRAIN_CORPUS_PATH.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                d = json.loads(line)
                txt = f"{d['topic']}: {d['text']}" if d.get("topic") else str(d.get("text", ""))
                covered.update(v42_tok.encode(txt, add_bos=False, add_eos=False))

        non_special_ids = {
            tid for tok, tid in v42_tok.vocab.items()
            if tok not in v42_tok.special_tokens
        }
        self.assertEqual(len(non_special_ids), 499992)
        self.assertEqual(len(non_special_ids - covered), 0)

    def test_chunked_cross_entropy_matches_full_cross_entropy_and_checkpoints_load(self):
        cfg = StarVSilver4Config(vocab_size=256, context_length=16, embedding_size=16, num_layers=1, num_heads=2, num_kv_heads=1, ffn_hidden_size=32)
        m = StarVSilver4LLM(cfg)
        m.eval()
        x = torch.randint(0, 256, (2, 8))
        y = torch.randint(0, 256, (2, 8))
        y[0, 5:] = -100
        full_logits = m(x).view(-1, 256)
        full_loss = torch.nn.functional.cross_entropy(full_logits, y.view(-1), ignore_index=-100)
        chunk_loss, valid = m.chunked_cross_entropy_loss(x, y, ignore_index=-100, chunk_tokens=3)
        self.assertEqual(valid, 13)
        self.assertAlmostEqual(float(chunk_loss.item()), float(full_loss.item()), places=5)

        if not (SILVER_V4_2_PRETRAINED_PATH.exists() and SILVER_V4_2_MODEL_PATH.exists()):
            self.skipTest("Silver-4 checkpoints not yet trained.")

        ckpt = torch.load(SILVER_V4_2_MODEL_PATH, map_location="cpu", weights_only=True)
        self.assertEqual(ckpt["version"], "v4.2")
        self.assertEqual(ckpt["version_name"], "Starv Silver-4")
        self.assertEqual(ckpt["vocab_size"], 500000)

        self.assertEqual(Path(MODEL_PATH).name, "starv_llm_v2.pt")
        self.assertEqual(Path(TOKENIZER_PATH).name, "starv_llm_v2_tokenizer.json")
        v2_engine = InferenceEngine()
        self.assertEqual(v2_engine.model_path.name, "starv_llm_v2.pt")

        v42_engine = InferenceEngine(version="silver-4")
        self.assertEqual(v42_engine.version, "v4.2")
        self.assertEqual(v42_engine.version_name, "Starv Silver-4")
        self.assertIsInstance(v42_engine.model, StarVSilver4LLM)
        self.assertEqual(v42_engine.config.vocab_size, 500000)
        self.assertIs(v42_engine.model.lm_head.weight, v42_engine.model.token_embedding.weight)

        reply = v42_engine.generate("Which model version are you?", max_new_tokens=50, temperature=0.0)
        self.assertIn("Silver", reply)

    def test_sft_datasets_have_zero_overlap_and_zero_unk(self):
        if not (SILVER_V4_2_TRAIN_CONV_PATH.exists() and SILVER_V4_2_HELDOUT_CONV_PATH.exists()):
            self.skipTest("Silver-4 SFT datasets not yet generated.")

        v42_tok = StarVWordIDTokenizer.load(SILVER_V4_2_TOKENIZER_PATH)
        unk_id = v42_tok.vocab["<UNK>"]

        train_rows = [json.loads(ln) for ln in SILVER_V4_2_TRAIN_CONV_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        held_rows = [json.loads(ln) for ln in SILVER_V4_2_HELDOUT_CONV_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]

        train_prompts = {" ".join(r["prompt"].lower().split()) for r in train_rows}
        held_prompts = {" ".join(r["prompt"].lower().split()) for r in held_rows}
        self.assertEqual(len(train_prompts & held_prompts), 0)

        for r in train_rows + held_rows:
            ids = v42_tok.encode(f"{r['prompt']} {r['answer']}", add_bos=False, add_eos=False)
            self.assertNotIn(unk_id, ids)


if __name__ == "__main__":
    unittest.main()
