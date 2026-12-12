import torch

from ai_core.semantic_pair_transformer_v7 import (
    SemanticPairTransformerV7
)


def main():

    vocab_size = 153

    model = SemanticPairTransformerV7(
        vocab_size=vocab_size
    )

    batch_size = 2
    sequence_length = 20

    token_ids = torch.randint(
        0,
        vocab_size,
        (batch_size, sequence_length)
    )

    segment_ids = torch.zeros(
        (batch_size, sequence_length),
        dtype=torch.long
    )

    # Second half belongs to Sentence B
    segment_ids[:, sequence_length // 2:] = 1

    attention_mask = torch.ones(
        (batch_size, sequence_length),
        dtype=torch.long
    )

    # Simulate padding
    attention_mask[:, -3:] = 0
    token_ids[:, -3:] = 0

    logits = model(
        token_ids=token_ids,
        segment_ids=segment_ids,
        attention_mask=attention_mask
    )

    print("V7 MODEL TEST")
    print("-" * 30)
    print("Input shape :", token_ids.shape)
    print("Output shape:", logits.shape)
    print("Output      :", logits.detach().tolist())
    print("Model test  : PASS")


if __name__ == "__main__":
    main()