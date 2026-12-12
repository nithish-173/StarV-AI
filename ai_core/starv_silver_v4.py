from dataclasses import dataclass

from ai_core.starv_silver_v3 import StarVSilverConfig, StarVSilverLLM


@dataclass
class StarVSilver2Config(StarVSilverConfig):
    """Configuration for Version 4 LLM ('Starv Silver-2', 150,000 Word IDs)."""

    vocab_size: int = 150000
    context_length: int = 128
    embedding_size: int = 96
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    ffn_hidden_size: int = 288
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    dropout: float = 0.06
    version: str = "v4"
    version_name: str = "Starv Silver-2"


class StarVSilver2LLM(StarVSilverLLM):
    """
    StarV Version 4 ('Starv Silver-2') LLM architecture operating on a 150,000-word
    (1.5 Lakh) Word-ID vocabulary trained across multi-domain Google concepts,
    connected sentence/paragraph composition, natural conversation, and question answering.
    """

    def __init__(self, config: StarVSilver2Config):
        super().__init__(config)
        self.version = getattr(config, "version", "v4")
        self.version_name = getattr(config, "version_name", "Starv Silver-2")
