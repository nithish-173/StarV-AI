
import sys
from pathlib import Path

import torch


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

V75_PATH = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_5.pt"
)

V710_PATH = (
    PROJECT_ROOT
    / "ai_core"
    / "semantic_pair_transformer_v7_10.pt"
)

DEVICE = torch.device("cpu")


# ============================================================
# Load checkpoint state dictionaries
# ============================================================

def load_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True,
    )

    if not isinstance(state, dict) or not state:
        raise ValueError(f"Invalid checkpoint state: {path}")

    return state


# ============================================================
# Weight analysis
# ============================================================

def main():
    print("=" * 72)
    print("V7.5 vs V7.10 WEIGHT ANALYSIS")
    print("=" * 72)
    print("Training: NO")
    print("Checkpoint modification: NO")

    v75 = load_checkpoint(V75_PATH)
    v710 = load_checkpoint(V710_PATH)

    keys75 = set(v75.keys())
    keys710 = set(v710.keys())

    if keys75 != keys710:
        print("\nWARNING: Checkpoint parameter keys differ.")
        print("Only in V7.5:", sorted(keys75 - keys710))
        print("Only in V7.10:", sorted(keys710 - keys75))
        print("Cannot perform a complete matching-weight comparison.")
        return

    total_parameters = 0
    changed_parameters = 0
    tensors_changed = 0
    tensors_total = 0

    total_squared_difference = 0.0
    total_squared_baseline = 0.0
    largest_absolute_change = 0.0

    print("\nPER-TENSOR ANALYSIS")
    print("-" * 72)

    for key in sorted(keys75):
        a = v75[key].detach().to(torch.float64)
        b = v710[key].detach().to(torch.float64)

        if a.shape != b.shape:
            print(f"SHAPE MISMATCH: {key}: {a.shape} vs {b.shape}")
            continue

        difference = b - a
        absolute_difference = difference.abs()

        count = a.numel()
        changed = int(torch.count_nonzero(difference).item())
        max_change = absolute_difference.max().item()
        mean_change = absolute_difference.mean().item()

        tensors_total += 1
        total_parameters += count
        changed_parameters += changed

        if changed:
            tensors_changed += 1

        largest_absolute_change = max(
            largest_absolute_change,
            max_change,
        )

        total_squared_difference += (
            difference * difference
        ).sum().item()

        total_squared_baseline += (
            a * a
        ).sum().item()

        print(
            f"{key}\n"
            f"  elements: {count:,}\n"
            f"  changed: {changed:,}\n"
            f"  mean absolute change: {mean_change:.8e}\n"
            f"  maximum absolute change: {max_change:.8e}"
        )

    if total_parameters == 0:
        raise RuntimeError("No matching parameters were compared.")

    difference_norm = total_squared_difference ** 0.5
    baseline_norm = total_squared_baseline ** 0.5

    relative_change = (
        difference_norm / baseline_norm
        if baseline_norm > 0
        else float("nan")
    )

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"Matching tensors: {tensors_total}")
    print(f"Tensors with changed values: {tensors_changed}")
    print(f"Total parameters compared: {total_parameters:,}")
    print(f"Parameters with changed values: {changed_parameters:,}")
    print(
        "Parameter change percentage: "
        f"{100 * changed_parameters / total_parameters:.4f}%"
    )
    print(f"Largest absolute parameter change: {largest_absolute_change:.8e}")
    print(f"Weight difference L2 norm: {difference_norm:.8e}")
    print(f"Relative weight change L2: {relative_change:.8e}")

    print("\nNo training performed.")
    print("No checkpoints modified.")
    print("=" * 72)


if __name__ == "__main__":
    main()
