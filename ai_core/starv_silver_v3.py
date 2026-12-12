from dataclasses import dataclass

from ai_core.starv_brain_52k import StarVBrainConfig, StarVBrainLLM


@dataclass
class StarVSilverConfig(StarVBrainConfig):
    """Configuration for Version 3 LLM ('Starv Silver', 100,000 Word IDs)."""

    vocab_size: int = 100000
    context_length: int = 192
    embedding_size: int = 128
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    ffn_hidden_size: int = 384
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    dropout: float = 0.06
    version: str = "v3"
    version_name: str = "Starv Silver"


class StarVSilverLLM(StarVBrainLLM):
    """
    StarV Version 3 ('Starv Silver') LLM architecture operating on a 100,000-word
    separate Word-ID vocabulary trained for cross-domain sentence connection,
    paragraph composition, natural conversation, and question answering.
    """

    def __init__(self, config: StarVSilverConfig):
        super().__init__(config)
        self.version = getattr(config, "version", "v3")
        self.version_name = getattr(config, "version_name", "Starv Silver")
