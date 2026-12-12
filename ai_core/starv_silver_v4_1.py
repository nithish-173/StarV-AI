from dataclasses import dataclass

from ai_core.starv_silver_v4 import StarVSilver2Config, StarVSilver2LLM


@dataclass
class StarVSilver3Config(StarVSilver2Config):
    """Configuration for Version 4.1 LLM ('Starv Silver-3', 250,000 Word IDs / 2.5 Lakhs)."""

    vocab_size: int = 250000
    context_length: int = 128
    embedding_size: int = 96
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    ffn_hidden_size: int = 288
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    dropout: float = 0.06
    version: str = "v4.1"
    version_name: str = "Starv Silver-3"


class StarVSilver3LLM(StarVSilver2LLM):
    """
    StarV Version 4.1 ('Starv Silver-3') LLM architecture operating on a 250,000-word
    (2.5 Lakh) Word-ID vocabulary trained across English, Tamil, Tanglish, Programming
    Languages, Google concepts, General Knowledge, sentence/paragraph composition,
    natural conversation, and user question answering.
    """

    def __init__(self, config: StarVSilver3Config):
        super().__init__(config)
        self.version = getattr(config, "version", "v4.1")
        self.version_name = getattr(config, "version_name", "Starv Silver-3")
