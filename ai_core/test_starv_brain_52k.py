import json
from pathlib import Path
import unittest

import torch

from ai_core.inference import MODEL_PATH, TOKENIZER_PATH
from ai_core.starv_brain_52k import StarVBrainConfig, StarVBrainLLM
from ai_core.word_id_tokenizer import SPECIAL_TOKENS, StarVWordIDTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_52K_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k_tokenizer.json"
PRETRAINED_52K_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k_pretrained.pt"
FINAL_52K_PATH = PROJECT_ROOT / "ai_core" / "starv_brain_52k.pt"
CONV_TRAIN_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_brain_conv_train.jsonl"
CONV_HELDOUT_PATH = PROJECT_ROOT / "learning" / "dataset" / "starv_brain_conv_heldout.jsonl"


class StarVBrain52KTests(unittest.TestCase):
    def test_word_id_tokenizer_52k_exact_and_roundtrip(self):
        self.assertTrue(TOKENIZER_52K_PATH.exists(), "52K tokenizer JSON must exist.")
        tok = StarVWordIDTokenizer.load(TOKENIZER_52K_PATH)
        self.assertEqual(len(tok.vocab), 52000)
        self.assertEqual(len(tok.reverse_vocab), 52000)
        for sp in SPECIAL_TOKENS:
            self.assertIn(sp, tok.vocab)

        unk_id = tok.vocab["<UNK>"]
        sample = "Hello! How does Cache-Control with ETag save bandwidth today?"
        ids = tok.encode(sample, add_bos=True, add_eos=True)
        self.assertNotIn(unk_id, ids)
        decoded = tok.decode(ids)
        self.assertIn("Hello!", decoded)
        self.assertIn("ETag", decoded)
        self.assertIn("bandwidth", decoded)

    def test_brain_architecture_and_checkpoints(self):
        self.assertTrue(PRETRAINED_52K_PATH.exists(), "Pretrained Brain checkpoint must exist.")
        self.assertTrue(FINAL_52K_PATH.exists(), "Post-trained Brain checkpoint must exist.")

        tok = StarVWordIDTokenizer.load(TOKENIZER_52K_PATH)
        ckpt = torch.load(FINAL_52K_PATH, map_location="cpu", weights_only=True)
        cfg = StarVBrainConfig(**ckpt["config"])
        self.assertEqual(cfg.vocab_size, 52000)
        self.assertEqual(ckpt["stage"], "posttrain_natural_conversation")

        model = StarVBrainLLM(cfg)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        self.assertIs(model.lm_head.weight, model.token_embedding.weight)

        inp = torch.tensor([tok.encode("Hello! How are you?", add_bos=True)], dtype=torch.long)
        logits = model(inp)
        self.assertEqual(logits.shape, (1, inp.shape[1], 52000))

        reply = model.generate_text(tok, "Hello!", max_new_tokens=30, temperature=0.0)
        self.assertTrue(len(reply.strip()) > 0)
        for forbidden in ("<UNK>", "<EOS>", "<PAD>", "<USER>"):
            self.assertNotIn(forbidden, reply)

    def test_heldout_conversation_zero_overlap_and_v2_default_preserved(self):
        self.assertEqual(Path(MODEL_PATH).name, "starv_llm_v2.pt")
        self.assertEqual(Path(TOKENIZER_PATH).name, "starv_llm_v2_tokenizer.json")
        self.assertTrue(CONV_TRAIN_PATH.exists())
        self.assertTrue(CONV_HELDOUT_PATH.exists())

        def _norms(path):
            out = set()
            with path.open("r", encoding="utf-8") as h:
                for line in h:
                    if line.strip():
                        p = json.loads(line)["prompt"]
                        out.add(" ".join(p.strip().lower().split()))
            return out

        self.assertEqual(len(_norms(CONV_TRAIN_PATH) & _norms(CONV_HELDOUT_PATH)), 0)


if __name__ == "__main__":
    unittest.main()
