import torch
import torch.nn as nn


class SemanticTransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        max_sequence_length=128,
        dropout=0.1
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_sequence_length = max_sequence_length

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            max_sequence_length,
            embedding_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.normalization = nn.LayerNorm(embedding_dim)

    def encode_tokens(self, token_ids):
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)

        batch_size, sequence_length = token_ids.shape

        if sequence_length > self.max_sequence_length:
            token_ids = token_ids[:, :self.max_sequence_length]
            sequence_length = self.max_sequence_length

        positions = torch.arange(
            sequence_length,
            device=token_ids.device
        ).unsqueeze(0).expand(batch_size, -1)

        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        x = self.transformer(x)

        # Mean pooling creates one vector for the whole sentence.
        sentence_vector = x.mean(dim=1)

        sentence_vector = self.normalization(
            sentence_vector
        )

        return sentence_vector

    def forward(self, token_ids):
        return self.encode_tokens(token_ids)

    def encode(self, token_ids):
        return self.encode_tokens(token_ids)