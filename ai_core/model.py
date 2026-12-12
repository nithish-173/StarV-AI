import torch
import torch.nn as nn

from ai_core.model_config import ModelConfig


class StarVModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_size
        )

        self.position_embedding = nn.Embedding(
            config.context_length,
            config.embedding_size
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embedding_size,
            nhead=config.num_heads,
            dim_feedforward=config.embedding_size * 4,
            dropout=config.dropout,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers
        )

        self.output_layer = nn.Linear(
            config.embedding_size,
            config.vocab_size
        )

    def forward(self, input_ids):
        batch_size, sequence_length = input_ids.shape

        positions = torch.arange(
            sequence_length,
            device=input_ids.device
        )

        token_embeddings = self.token_embedding(input_ids)

        position_embeddings = self.position_embedding(
            positions
        )

        x = token_embeddings + position_embeddings

        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=input_ids.device
            ),
            diagonal=1
        )

        x = self.transformer(x, mask=causal_mask)

        logits = self.output_layer(x)

        return logits


if __name__ == "__main__":
    config = ModelConfig()

    model = StarVModel(config)

    test_input = torch.randint(
        0,
        config.vocab_size,
        (1, 16)
    )

    output = model(test_input)

    print("=== STARV MODEL ===")
    print(f"Input shape:  {test_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Parameters:   {sum(p.numel() for p in model.parameters()):,}")

    print("\nMODEL: WORKING")


PersonalAIModel = StarVModel