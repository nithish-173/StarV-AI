from learning.evaluation.approved_dataset import ApprovedDataset


def main():
    dataset = ApprovedDataset()

    approved = dataset.get_approved_candidates()

    print("Approved candidates:", len(approved))

    result = dataset.export()

    print("Export result:", result)

    training_data = dataset.read_training_data()

    print("Training records:", len(training_data))

    checks = [
        isinstance(approved, list),
        isinstance(result, dict),
        "approved_count" in result,
        "output_file" in result,
        isinstance(training_data, list),
        len(training_data) == len(approved),
    ]

    if all(checks):
        print("\nApproved Dataset Test: PASS")
    else:
        raise SystemExit(
            "\nApproved Dataset Test: FAIL"
        )


if __name__ == "__main__":
    main()