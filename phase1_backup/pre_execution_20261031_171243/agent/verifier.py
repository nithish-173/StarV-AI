class ActionVerifier:

    def verify(self, result):
        """
        Verify the result of a single action.
        """

        if not result:
            return {
                "verified": False,
                "reason": "No result received."
            }

        status = result.get("status")

        if status == "success":
            return {
                "verified": True,
                "reason": "Action completed successfully."
            }

        if status == "blocked":
            return {
                "verified": False,
                "reason": result.get(
                    "reason",
                    "Action was blocked."
                )
            }

        if status == "error":
            return {
                "verified": False,
                "reason": result.get(
                    "message",
                    "Action failed."
                )
            }

        return {
            "verified": False,
            "reason": "Unknown action status."
        }


if __name__ == "__main__":

    verifier = ActionVerifier()

    test_result = {
        "status": "success",
        "action": "open_application"
    }

    print(
        verifier.verify(test_result)
    )