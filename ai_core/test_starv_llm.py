import json
import unittest
from pathlib import Path

import torch

from ai_core.inference import (
    InferenceEngine,
    MODEL_PATH,
    TOKENIZER_PATH,
    V1_MODEL_PATH,
    V1_TOKENIZER_PATH,
)
from ai_core.llm_tokenizer import StarVByteBPETokenizer
from ai_core.starv_llm import StarVLLM, StarVLLMConfig


class StarVLLMTests(unittest.TestCase):

    def test_tokenizer_lossless_roundtrip_without_unk(self):
        tokenizer = StarVByteBPETokenizer()
        samples = [
            "What is a CPU?",
            "Hello StarV! Explain RAM vs. SSD (256 GB) & Python 3.12.",
            "def add(a, b): return a + b",
        ]
        tokenizer.train(samples, target_vocab_size=320, min_frequency=2)

        for text in samples + ["Unseen token XYZ_999 @#$%"]:
            encoded = tokenizer.encode(text, add_bos=True, add_eos=False)
            self.assertEqual(encoded[0], tokenizer.vocab["<BOS>"])
            self.assertNotIn(tokenizer.vocab["<UNK>"], encoded)
            self.assertNotIn(tokenizer.vocab["<EOS>"], encoded)
            decoded = tokenizer.decode(encoded)
            self.assertEqual(decoded, text)

    def test_starv_llm_forward_shape_and_weight_tying(self):
        config = StarVLLMConfig(
            vocab_size=320,
            context_length=64,
            embedding_size=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            ffn_hidden_size=128,
            dropout=0.0,
        )
        model = StarVLLM(config)
        self.assertIs(model.lm_head.weight, model.token_embedding.weight)

        input_ids = torch.randint(0, config.vocab_size, (2, 12))
        logits = model(input_ids)
        self.assertEqual(logits.shape, (2, 12, config.vocab_size))

    def test_saved_v2_and_v1_checkpoints_and_tokenizers_exist(self):
        self.assertTrue(Path(MODEL_PATH).is_file())
        self.assertEqual(Path(MODEL_PATH).name, "starv_llm_v2.pt")
        self.assertTrue(Path(TOKENIZER_PATH).is_file())
        self.assertEqual(Path(TOKENIZER_PATH).name, "starv_llm_v2_tokenizer.json")
        self.assertGreater(Path(MODEL_PATH).stat().st_size, 10_000_000)

        self.assertTrue(Path(V1_MODEL_PATH).is_file())
        self.assertTrue(Path(V1_TOKENIZER_PATH).is_file())

    def test_v2_corpus_meets_52k_word_target_with_zero_overlap(self):
        summary_path = (
            Path(__file__).resolve().parents[1]
            / "learning"
            / "dataset"
            / "starv_llm_v2_summary.json"
        )
        self.assertTrue(summary_path.is_file())
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(summary["total_words"], 52000)
        self.assertEqual(summary["train_heldout_prompt_overlap"], 0)

    def test_inference_engine_uses_starv_llm_v2_and_preserves_v1(self):
        engine = InferenceEngine()
        self.assertIsInstance(engine.model, StarVLLM)
        self.assertIsInstance(engine.tokenizer, StarVByteBPETokenizer)
        self.assertFalse(engine.model.training)
        self.assertEqual(engine.model_path.name, "starv_llm_v2.pt")
        self.assertEqual(len(engine.tokenizer.vocab), 4096)

        reply = engine.generate("Hello!", max_new_tokens=64)
        self.assertIsInstance(reply, str)
        self.assertTrue(reply.strip())
        self.assertNotIn("<UNK>", reply)
        self.assertNotIn("<EOS>", reply)

        v1_engine = InferenceEngine(
            model_path=V1_MODEL_PATH,
            tokenizer_path=V1_TOKENIZER_PATH,
        )
        self.assertIsInstance(v1_engine.model, StarVLLM)
        self.assertEqual(len(v1_engine.tokenizer.vocab), 1024)


if __name__ == "__main__":
    unittest.main()
