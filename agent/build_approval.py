class BuildApproval:

    PREVIEW_READY = "PREVIEW_READY"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    CHANGES_REQUESTED = "CHANGES_REQUESTED"

    def __init__(self):

        self.status = self.PREVIEW_READY

    # =========================================================
    # WAIT FOR USER
    # =========================================================

    def request_approval(self):

        self.status = self.WAITING_FOR_APPROVAL

        return {
            "status": self.status,
            "message": "Waiting for user approval."
        }

    # =========================================================
    # APPROVE
    # =========================================================

    def approve(self):

        self.status = self.APPROVED

        return {
            "status": self.status,
            "approved": True,
            "message": "Build approved by user."
        }

    # =========================================================
    # REJECT
    # =========================================================

    def reject(self):

        self.status = self.REJECTED

        return {
            "status": self.status,
            "approved": False,
            "message": "Build rejected by user."
        }

    # =========================================================
    # REQUEST CHANGES
    # =========================================================

    def request_changes(self, changes):

        self.status = self.CHANGES_REQUESTED

        return {
            "status": self.status,
            "approved": False,
            "changes": changes,
            "message": "Changes requested before build."
        }

    # =========================================================
    # CAN BUILD
    # =========================================================

    def can_build(self):

        return self.status == self.APPROVED

    # =========================================================
    # CURRENT STATUS
    # =========================================================

    def get_status(self):

        return self.status


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    approval = BuildApproval()

    print("BUILD APPROVAL TEST")
    print("-------------------")

    print(
        approval.request_approval()
    )

    print(
        "Current:",
        approval.get_status()
    )

    print(
        approval.request_changes(
            [
                "Add attendance screen",
                "Add reports screen"
            ]
        )
    )

    print(
        "Current:",
        approval.get_status()
    )

    print(
        approval.request_approval()
    )

    print(
        approval.approve()
    )

    print(
        "Current:",
        approval.get_status()
    )

    print(
        "Can Build:",
        approval.can_build()
    )