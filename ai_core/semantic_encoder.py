import torch
import torch.nn as nn

from learning.dataset.semantic_tokenizer import SemanticTokenizer


class SemanticEncoder(nn.Module):

    def __init__(
        self,
        vocab_size=None,
        embedding_dim=128,
        hidden_dim=128
    ):
        super().__init__()

        self.tokenizer = SemanticTokenizer()

        # If vocabulary already exists, use its size.
        if vocab_size is None:
            vocab_size = len(self.tokenizer)

        # Minimum size for a valid embedding layer.
        vocab_size = max(vocab_size, 2)

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.encoder = nn.Sequential(
            nn.Linear(
                embedding_dim,
                hidden_dim
            ),
            nn.ReLU(),
            nn.Linear(
                hidden_dim,
                embedding_dim
            )
        )

    # =========================================================
    # TOKEN ID ENCODING
    # =========================================================

    def encode_tokens(self, token_ids):

        embeddings = self.embedding(
            token_ids
        )

        if embeddings.dim() == 1:
            embeddings = embeddings.unsqueeze(0)

        sentence_embedding = embeddings.mean(
            dim=0
        )

        encoded = self.encoder(
            sentence_embedding
        )

        return encoded

    # =========================================================
    # TEXT ENCODING
    # =========================================================

    def encode(self, text):

        token_ids = self.tokenizer.encode(
            text
        )

        # Empty input
        if not token_ids:

            return torch.zeros(
                self.embedding_dim
            )

        token_ids = torch.tensor(
            token_ids,
            dtype=torch.long
        )

        return self.encode_tokens(
            token_ids
        )

    # =========================================================
    # FORWARD
    # =========================================================

    def forward(self, token_ids):

        return self.encode_tokens(
            token_ids
        )