import json
from pathlib import Path


class PermissionManager:

    def __init__(self):
        self.permission_file = (
            Path(__file__).parent / "permissions.json"
        )

        self.permissions = self._load_permissions()

    # -------------------------
    # LOAD PERMISSIONS
    # -------------------------

    def _load_permissions(self):

        if not self.permission_file.exists():
            return {}

        with open(
            self.permission_file,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    # -------------------------
    # SAVE PERMISSIONS
    # -------------------------

    def _save_permissions(self):

        with open(
            self.permission_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.permissions,
                file,
                indent=4
            )

    # -------------------------
    # ALLOW
    # -------------------------

    def allow(self, resource):

        self.permissions[resource] = True

        self._save_permissions()

    # -------------------------
    # DENY
    # -------------------------

    def deny(self, resource):

        self.permissions[resource] = False

        self._save_permissions()

    # -------------------------
    # CHECK PERMISSION
    # -------------------------

    def is_allowed(self, resource):

        resource = resource.lower().strip()

        for permission, allowed in self.permissions.items():

            if permission.lower().strip() == resource:
                return allowed

        return False

    # -------------------------
    # GET ALL PERMISSIONS
    # -------------------------

    def get_permissions(self):

        return self.permissions


# =================================
# TEST
# =================================

if __name__ == "__main__":

    permission = PermissionManager()

    permission.allow("VS Code")

    print(
        "VS Code allowed:",
        permission.is_allowed("VS Code")
    )

    print(
        "Chrome allowed:",
        permission.is_allowed("Chrome")
    )