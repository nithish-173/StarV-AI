class ModelConfig:
    def __init__(
        self,
        vocab_size=8000,
        context_length=256,
        embedding_size=256,
        num_layers=4,
        num_heads=4,
        dropout=0.1
    ):
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.embedding_size = embedding_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout

    def to_dict(self):
        return {
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "embedding_size": self.embedding_size,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "dropout": self.dropout
        }


if __name__ == "__main__":
    config = ModelConfig()

    print("=== STARV MODEL CONFIG ===")

    for key, value in config.to_dict().items():
        print(f"{key}: {value}")

    print("\nMODEL CONFIG: WORKING")