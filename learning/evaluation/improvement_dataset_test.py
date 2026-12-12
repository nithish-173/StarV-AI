from learning.evaluation.improvement_dataset import ImprovementDataset


def main():
    dataset = ImprovementDataset()

    candidate = dataset.add_candidate(
        task="Python Functions Test",
        input_data="Explain function parameters",
        expected_output="Correct explanation",
        actual_output="Incomplete explanation",
        reason="Missing parameter concepts",
        score=58,
    )

    initial_status = candidate["status"]

    pending = dataset.get_pending()
    approved_before = dataset.get_approved()

    approved = dataset.approve(candidate["id"])

    approved_after = dataset.get_approved()

    rejected_test = dataset.add_candidate(
        task="Python Loops Test",
        input_data="Explain for loop",
        expected_output="Correct explanation",
        actual_output="Incorrect explanation",
        reason="Incorrect loop behavior",
        score=40,
    )

    rejected_initial_status = rejected_test["status"]

    rejected = dataset.reject(
        rejected_test["id"]
    )

    print("Candidate created:", bool(candidate))
    print("Initial status:", initial_status)
    print("Pending candidates:", len(pending))
    print("Approved before:", len(approved_before))
    print("Approval result:", approved)
    print("Approved after:", len(approved_after))
    print("Rejection result:", rejected)

    checks = [
        bool(candidate),
        initial_status == "pending_review",
        len(pending) >= 1,
        approved is True,
        candidate["status"] == "approved",
        len(approved_after) >= 1,
        rejected_initial_status == "pending_review",
        rejected is True,
        rejected_test["status"] == "rejected",
    ]

    if all(checks):
        print("\nImprovement Dataset Test: PASS")
    else:
        raise SystemExit(
            "\nImprovement Dataset Test: FAIL"
        )


if __name__ == "__main__":
    main()