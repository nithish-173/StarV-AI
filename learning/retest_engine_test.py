from learning.retest_engine import RetestEngine


def main():
    engine = RetestEngine()

    # PASS case
    passed_result = {
        "evaluation": {
            "passed": True,
            "next_stage": "MASTER",
            "score": 100.0
        }
    }

    if engine.should_retest(passed_result):
        print("PASS case: FAIL")
        return

    pass_action = engine.get_retest_action(
        passed_result
    )

    if pass_action["action"] != "MASTER":
        print("PASS action test: FAIL")
        return

    # REVIEW / RETEST case
    review_result = {
        "evaluation": {
            "passed": False,
            "next_stage": "REVIEW",
            "score": 60.0
        }
    }

    if not engine.should_retest(review_result):
        print("REVIEW retest detection: FAIL")
        return

    review_action = engine.get_retest_action(
        review_result
    )

    if review_action["action"] != "REVIEW_AND_RETEST":
        print("REVIEW action test: FAIL")
        return

    # RELEARN case
    relearn_result = {
        "evaluation": {
            "passed": False,
            "next_stage": "RELEARN",
            "score": 40.0
        }
    }

    if not engine.should_retest(relearn_result):
        print("RELEARN retest detection: FAIL")
        return

    relearn_action = engine.get_retest_action(
        relearn_result
    )

    if relearn_action["action"] != "RELEARN_AND_RETEST":
        print("RELEARN action test: FAIL")
        return

    print("PASS case: MASTER")
    print("REVIEW case: REVIEW_AND_RETEST")
    print("RELEARN case: RELEARN_AND_RETEST")
    print("Retest Engine Test: PASS")


if __name__ == "__main__":
    main()