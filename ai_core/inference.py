import json
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_core.llm_tokenizer import StarVByteBPETokenizer
from ai_core.model import StarVModel
from ai_core.model_config import ModelConfig
from ai_core.starv_bpe_v5 import (
    STARV_BPE_V5_MODEL_PATH,
    STARV_BPE_V5_TOKENIZER_PATH,
    StarVMultilingualCodeBPETokenizer,
)
from ai_core.starv_llm import StarVLLM, StarVLLMConfig
from ai_core.starv_silver_v3 import StarVSilverConfig, StarVSilverLLM
from ai_core.starv_silver_v4 import StarVSilver2Config, StarVSilver2LLM
from ai_core.starv_silver_v4_1 import StarVSilver3Config, StarVSilver3LLM
from ai_core.starv_silver_v4_2 import StarVSilver4Config, StarVSilver4LLM
from ai_core.tokenizer import SimpleTokenizer
from ai_core.word_id_tokenizer import StarVWordIDTokenizer


# --------------------------------------------------
# Paths
# --------------------------------------------------

MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_llm_v2.pt"
TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_llm_v2_tokenizer.json"

SILVER_V4_2_MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2.pt"
SILVER_V4_2_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_2_tokenizer.json"
V4_2_MODEL_PATH = SILVER_V4_2_MODEL_PATH
V4_2_TOKENIZER_PATH = SILVER_V4_2_TOKENIZER_PATH

SILVER_V4_1_MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1.pt"
SILVER_V4_1_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_1_tokenizer.json"
V4_1_MODEL_PATH = SILVER_V4_1_MODEL_PATH
V4_1_TOKENIZER_PATH = SILVER_V4_1_TOKENIZER_PATH

SILVER_V4_MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4.pt"
SILVER_V4_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v4_tokenizer.json"
V4_MODEL_PATH = SILVER_V4_MODEL_PATH
V4_TOKENIZER_PATH = SILVER_V4_TOKENIZER_PATH

SILVER_V3_MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v3.pt"
SILVER_V3_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_silver_v3_tokenizer.json"
V3_MODEL_PATH = SILVER_V3_MODEL_PATH
V3_TOKENIZER_PATH = SILVER_V3_TOKENIZER_PATH

V1_MODEL_PATH = PROJECT_ROOT / "ai_core" / "starv_llm_v1.pt"
V1_TOKENIZER_PATH = PROJECT_ROOT / "ai_core" / "starv_llm_v1_tokenizer.json"

LEGACY_MODEL_PATH = PROJECT_ROOT / "ai_core" / "personal_ai_model.pt"
LEGACY_VOCAB_PATH = PROJECT_ROOT / "ai_core" / "vocabulary.json"


# --------------------------------------------------
# Inference Engine
# --------------------------------------------------

class InferenceEngine:
    """Local PyTorch LLM inference engine defaulting to StarVLLM."""

    def __init__(
        self,
        model_path=None,
        tokenizer_path=None,
        use_legacy=False,
        version=None,
    ):
        self.device = torch.device("cpu")
        self.use_legacy = bool(use_legacy)
        self.version = str(version or "").strip().lower() or None
        self.version_name = None
        self.ollama_client = None

        if self.version == "ollama" or (self.version and self.version.startswith("ollama:")):
            from ai_core.ollama_client import OllamaClient

            explicit_model = None
            if self.version.startswith("ollama:"):
                explicit_model = self.version.split(":", 1)[1].strip() or None
            self.ollama_client = OllamaClient(model=explicit_model)
            self.version = "ollama"
            self.version_name = (
                f"Ollama ({self.ollama_client.model})"
                if self.ollama_client.model
                else "Ollama (Latest)"
            )
            self.model = self.ollama_client
            self.tokenizer = None
            return

        if self.use_legacy:
            self._init_legacy(
                model_path or LEGACY_MODEL_PATH,
                tokenizer_path or LEGACY_VOCAB_PATH,
            )
            return

        if model_path is None and self.version in {"v5", "5.0", "bpe-v5", "starv-bpe", "starv_bpe_v5"}:
            target_model = Path(STARV_BPE_V5_MODEL_PATH)
            target_tokenizer = Path(tokenizer_path or STARV_BPE_V5_TOKENIZER_PATH)
        elif model_path is None and self.version in {"v4.2", "4.2", "silver-4", "silver4", "starv_silver_4", "starv-silver-4"}:
            target_model = Path(SILVER_V4_2_MODEL_PATH)
            target_tokenizer = Path(tokenizer_path or SILVER_V4_2_TOKENIZER_PATH)
        elif model_path is None and self.version in {"v4.1", "4.1", "silver-3", "silver3", "starv_silver_3", "starv-silver-3"}:
            target_model = Path(SILVER_V4_1_MODEL_PATH)
            target_tokenizer = Path(tokenizer_path or SILVER_V4_1_TOKENIZER_PATH)
        elif model_path is None and self.version in {"v4", "4", "silver-2", "silver2", "starv_silver_2", "starv-silver-2"}:
            target_model = Path(SILVER_V4_MODEL_PATH)
            target_tokenizer = Path(tokenizer_path or SILVER_V4_TOKENIZER_PATH)
        elif model_path is None and self.version in {"v3", "3", "silver", "starv_silver", "starv-silver"}:
            target_model = Path(SILVER_V3_MODEL_PATH)
            target_tokenizer = Path(tokenizer_path or SILVER_V3_TOKENIZER_PATH)
        elif model_path is None and self.version in {"v1", "1"}:
            target_model = Path(V1_MODEL_PATH)
            target_tokenizer = Path(tokenizer_path or V1_TOKENIZER_PATH)
        else:
            target_model = Path(model_path or MODEL_PATH)
            target_tokenizer = Path(tokenizer_path or TOKENIZER_PATH)

        if not target_model.is_file() or not target_tokenizer.is_file():
            if model_path is None and tokenizer_path is None and V1_MODEL_PATH.is_file() and V1_TOKENIZER_PATH.is_file():
                target_model = V1_MODEL_PATH
                target_tokenizer = V1_TOKENIZER_PATH
            else:
                self.use_legacy = True
                self._init_legacy(LEGACY_MODEL_PATH, LEGACY_VOCAB_PATH)
                return

        self.model_path = target_model
        self.tokenizer_path = target_tokenizer

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True,
        )

        config_dict = dict(checkpoint.get("config", {}))
        ckpt_version = str(checkpoint.get("version", "")).lower()
        ckpt_ver_name = str(checkpoint.get("version_name", "")).lower()
        is_bpe_v5 = (
            ckpt_version in {"v5", "5.0", "bpe-v5"}
            or "bpe-v5" in ckpt_ver_name
            or self.model_path.name == STARV_BPE_V5_MODEL_PATH.name
        )
        is_silver_v4_2 = (
            not is_bpe_v5
            and (
                ckpt_version in {"v4.2", "4.2"}
                or "silver-4" in ckpt_ver_name
                or self.model_path.name == SILVER_V4_2_MODEL_PATH.name
            )
        )
        is_silver_v4_1 = (
            not is_silver_v4_2
            and (
                ckpt_version in {"v4.1", "4.1"}
                or "silver-3" in ckpt_ver_name
                or self.model_path.name == SILVER_V4_1_MODEL_PATH.name
            )
        )
        is_silver_v4 = (
            not is_silver_v4_1
            and (
                ckpt_version == "v4"
                or "silver-2" in ckpt_ver_name
                or self.model_path.name == SILVER_V4_MODEL_PATH.name
            )
        )
        is_silver_v3 = (
            not is_silver_v4_1
            and not is_silver_v4
            and (
                ckpt_version == "v3"
                or "silver" in ckpt_ver_name
                or self.model_path.name == SILVER_V3_MODEL_PATH.name
            )
        )

        if is_bpe_v5:
            self.tokenizer = StarVMultilingualCodeBPETokenizer.load(self.tokenizer_path)
            config_dict.setdefault("vocab_size", len(self.tokenizer.vocab))
            self.config = StarVLLMConfig(**config_dict)
            self.model = StarVLLM(self.config).to(self.device)
            self.model.load_state_dict(checkpoint["model_state"], strict=True)
            self.model.eval()
            self.version = "v5"
            self.version_name = checkpoint.get("version_name", "StarV BPE-V5")
            print(f"StarV LLM loaded ({self.version_name} / {self.model_path.name}).")
            return

        if is_silver_v4_2:
            self.tokenizer = StarVWordIDTokenizer.load(self.tokenizer_path)
            config_dict.setdefault("vocab_size", len(self.tokenizer.vocab))
            self.config = StarVSilver4Config(**config_dict)
            self.model = StarVSilver4LLM(self.config).to(self.device)
            self.model.load_state_dict(checkpoint["model_state"], strict=True)
            self.model.eval()
            self.version = "v4.2"
            self.version_name = checkpoint.get("version_name", "Starv Silver-4")
            print(f"StarV LLM loaded ({self.version_name} / {self.model_path.name}).")
            return

        if is_silver_v4_1:
            self.tokenizer = StarVWordIDTokenizer.load(self.tokenizer_path)
            config_dict.setdefault("vocab_size", len(self.tokenizer.vocab))
            self.config = StarVSilver3Config(**config_dict)
            self.model = StarVSilver3LLM(self.config).to(self.device)
            self.model.load_state_dict(checkpoint["model_state"], strict=True)
            self.model.eval()
            self.version = "v4.1"
            self.version_name = checkpoint.get("version_name", "Starv Silver-3")
            print(f"StarV LLM loaded ({self.version_name} / {self.model_path.name}).")
            return

        if is_silver_v4:
            self.tokenizer = StarVWordIDTokenizer.load(self.tokenizer_path)
            config_dict.setdefault("vocab_size", len(self.tokenizer.vocab))
            self.config = StarVSilver2Config(**config_dict)
            self.model = StarVSilver2LLM(self.config).to(self.device)
            self.model.load_state_dict(checkpoint["model_state"], strict=True)
            self.model.eval()
            self.version = "v4"
            self.version_name = checkpoint.get("version_name", "Starv Silver-2")
            print(f"StarV LLM loaded ({self.version_name} / {self.model_path.name}).")
            return

        if is_silver_v3:
            self.tokenizer = StarVWordIDTokenizer.load(self.tokenizer_path)
            config_dict.setdefault("vocab_size", len(self.tokenizer.vocab))
            self.config = StarVSilverConfig(**config_dict)
            self.model = StarVSilverLLM(self.config).to(self.device)
            self.model.load_state_dict(checkpoint["model_state"], strict=True)
            self.model.eval()
            self.version = "v3"
            self.version_name = checkpoint.get("version_name", "Starv Silver")
            print(f"StarV LLM loaded ({self.version_name} / {self.model_path.name}).")
            return

        self.tokenizer = StarVByteBPETokenizer.load(self.tokenizer_path)
        config_dict.setdefault("vocab_size", len(self.tokenizer.vocab))
        self.config = StarVLLMConfig(**config_dict)

        self.model = StarVLLM(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"], strict=True)
        self.model.eval()

        print(f"StarV LLM loaded ({self.model_path.name}).")

    def _init_legacy(self, model_path, vocab_path):
        self.model_path = Path(model_path)
        self.tokenizer_path = Path(vocab_path)

        with open(self.tokenizer_path, "r", encoding="utf-8") as file:
            vocabulary = json.load(file)

        vocabulary = {
            token: int(token_id) for token, token_id in vocabulary.items()
        }
        self.tokenizer = SimpleTokenizer(vocabulary=vocabulary)

        self.config = ModelConfig(
            vocab_size=len(vocabulary),
            context_length=256,
            embedding_size=256,
            num_layers=4,
            num_heads=4,
            dropout=0.1,
        )
        self.model = StarVModel(self.config).to(self.device)

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=False,
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        print("StarV legacy model loaded.")

    # --------------------------------------------------
    # Generate response
    # --------------------------------------------------

    def generate(
        self,
        text,
        max_new_tokens=80,
        temperature=0.0,
        top_k=20,
        repetition_penalty=1.12,
    ):
        if self.use_legacy:
            return self._generate_legacy(text, max_new_tokens=max_new_tokens)

        if getattr(self, "version", None) == "ollama" and getattr(self, "ollama_client", None) is not None:
            prompt_text = str(text or "").strip()
            if not prompt_text:
                return ""
            return self.ollama_client.generate(
                prompt_text,
                max_length=max(80, int(max_new_tokens or 220)),
                temperature=float(temperature or 0.2),
            )

        prompt_text = str(text or "").strip()
        if not prompt_text:
            return ""

        if "<ASSISTANT>" not in prompt_text:
            formatted = self.tokenizer.format_chat(prompt_text)
        else:
            formatted = prompt_text

        token_ids = self.tokenizer.encode(
            formatted,
            add_bos=True,
            add_eos=False,
        )
        context_limit = self.config.context_length
        if len(token_ids) >= context_limit:
            token_ids = token_ids[-(context_limit - 1) :]

        input_ids = torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=self.device,
        )

        stop_ids = {
            self.tokenizer.vocab["<EOS>"],
            self.tokenizer.vocab["<PAD>"],
            self.tokenizer.vocab["<BOS>"],
            self.tokenizer.vocab["<USER>"],
        }

        generated = []
        with torch.no_grad():
            unk_id = self.tokenizer.vocab.get("<UNK>")
            pad_id = self.tokenizer.vocab.get("<PAD>")
            for _ in range(max_new_tokens):
                input_context = input_ids[:, -context_limit:]
                logits = self.model(input_context)[:, -1, :].squeeze(0)
                if unk_id is not None and isinstance(self.tokenizer, StarVWordIDTokenizer):
                    logits[unk_id] = float("-inf")
                if pad_id is not None:
                    logits[pad_id] = float("-inf")

                if repetition_penalty and repetition_penalty > 1.0 and generated:
                    for prev_id in set(generated[-24:]):
                        if logits[prev_id] > 0:
                            logits[prev_id] /= repetition_penalty
                        else:
                            logits[prev_id] *= repetition_penalty

                if temperature and temperature > 0.0:
                    scaled = logits / temperature
                    if top_k and top_k > 0:
                        k = min(int(top_k), scaled.numel())
                        top_vals, _ = torch.topk(scaled, k)
                        scaled = scaled.masked_fill(
                            scaled < top_vals[-1],
                            float("-inf"),
                        )
                    probs = torch.softmax(scaled, dim=-1)
                    next_token_id = int(torch.multinomial(probs, num_samples=1).item())
                else:
                    next_token_id = int(torch.argmax(logits, dim=-1).item())

                if next_token_id in stop_ids:
                    break

                generated.append(next_token_id)
                next_tensor = torch.tensor(
                    [[next_token_id]],
                    dtype=torch.long,
                    device=self.device,
                )
                input_ids = torch.cat([input_ids, next_tensor], dim=1)

        return self.tokenizer.decode(generated).strip()

    def _generate_legacy(self, text, max_new_tokens=30):
        token_ids = self.tokenizer.encode(text)
        input_ids = torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=self.device,
        )

        with torch.no_grad():
            for _ in range(max_new_tokens):
                input_context = input_ids[:, -256:]
                output = self.model(input_context)
                next_token_logits = output[:, -1, :]
                next_token = torch.argmax(
                    next_token_logits,
                    dim=-1,
                    keepdim=True,
                )
                input_ids = torch.cat([input_ids, next_token], dim=1)
                if next_token.item() == self.tokenizer.vocab["<EOS>"]:
                    break

        prompt_length = len(token_ids)
        generated_ids = input_ids[0, prompt_length:].tolist()
        return self.tokenizer.decode(generated_ids)


# --------------------------------------------------
# Test
# --------------------------------------------------

if __name__ == "__main__":
    print("=== STARV LLM INFERENCE ===")
    engine = InferenceEngine()
    question = input("\nYou: ")
    response = engine.generate(question)
    print(f"\nStarV: {response}")
