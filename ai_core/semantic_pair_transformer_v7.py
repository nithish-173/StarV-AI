import torch
import torch.nn as nn


class SemanticPairTransformerV7(nn.Module):
    """
    V7 Pair-Aware Semantic Transformer

    Input:
        Sentence A + <SEP> + Sentence B

    Output:
        Binary classification logit
        > 0  -> SAME
        < 0  -> DIFFERENT
    """

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        max_sequence_length=256,
        dropout=0.1,
        num_segments=2,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_sequence_length = max_sequence_length

        # Token representation
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        # Position representation
        self.position_embedding = nn.Embedding(
            max_sequence_length,
            embedding_dim
        )

        # Sentence A / Sentence B representation
        self.segment_embedding = nn.Embedding(
            num_segments,
            embedding_dim
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.layer_norm = nn.LayerNorm(embedding_dim)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        token_ids,
        segment_ids,
        attention_mask=None,
    ):
        """
        token_ids:
            [batch_size, sequence_length]

        segment_ids:
            [batch_size, sequence_length]

        attention_mask:
            1 = real token
            0 = padding
        """

        batch_size, sequence_length = token_ids.shape

        if sequence_length > self.max_sequence_length:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds "
                f"maximum {self.max_sequence_length}"
            )

        # Position IDs
        position_ids = torch.arange(
            sequence_length,
            device=token_ids.device
        ).unsqueeze(0).expand(batch_size, -1)

        # Embeddings
        token_emb = self.token_embedding(token_ids)
        position_emb = self.position_embedding(position_ids)
        segment_emb = self.segment_embedding(segment_ids)

        x = token_emb + position_emb + segment_emb

        # Padding mask
        padding_mask = None

        if attention_mask is not None:
            padding_mask = attention_mask == 0

        # Transformer
        x = self.encoder(
            x,
            src_key_padding_mask=padding_mask
        )

        x = self.layer_norm(x)

        # Use first token representation
        pooled = x[:, 0, :]

        # Binary classification
        logits = self.classifier(pooled).squeeze(-1)

        return logits