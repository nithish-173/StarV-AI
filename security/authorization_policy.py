class AuthorizationPolicy:
    """
    Central authorization layer.

    An action is allowed only when both:
    1. The corresponding SecurityManager setting is enabled.
    2. Every required PermissionManager permission is allowed.

    This class does not modify permission settings.
    """

    ACTION_POLICIES = {
        "open_application": {
            "security": "external_application_access",
            "permissions": [],
            "dynamic_application_permission": True,
        },
        "type_text": {
            "security": "computer_control",
            "permissions": ["Computer Control", "Type Text"],
        },
        "press_key": {
            "security": "computer_control",
            "permissions": ["Computer Control", "Press Key"],
        },
        "create_project": {
            "security": "file_access",
            "permissions": ["Create Projects"],
        },
        "create_folder": {
            "security": "file_access",
            "permissions": ["Create Folders"],
        },
        "create_file": {
            "security": "file_access",
            "permissions": ["Create Files"],
        },
        "write_file": {
            "security": "file_access",
            "permissions": ["Write Files"],
        },
        "read_file": {
            "security": "file_access",
            "permissions": ["Read Files"],
        },
        "run_python": {
            "security": "code_execution",
            "permissions": ["Code Execution"],
        },
    }

    ANDROID_ACTION_PERMISSIONS = {
        ("open_android_application", "whatsapp"): "Android WhatsApp Open",
        ("close_android_application", "whatsapp"): "Android WhatsApp Close",
        ("open_android_application", "instagram"): "Android Instagram Open",
        ("open_android_application", "calendar"): "Android Calendar Open",
    }
    INTERNAL_ACTIONS = {"wait"}

    def __init__(self, security_manager, permission_manager):
        if security_manager is None or permission_manager is None:
            raise ValueError(
                "Both SecurityManager and PermissionManager are required."
            )

        self.security_manager = security_manager
        self.permission_manager = permission_manager

    @staticmethod
    def _blocked(action, reason):
        return {
            "allowed": False,
            "status": "blocked",
            "action": action,
            "reason": reason,
        }

    @staticmethod
    def _authorized(action):
        return {
            "allowed": True,
            "status": "authorized",
            "action": action,
            "reason": "All required permissions granted.",
        }

    def authorize_step(self, step):
        if not isinstance(step, dict):
            return self._blocked(
                None,
                "Invalid action step. Expected a dictionary.",
            )

        action = step.get("action")

        if not isinstance(action, str) or not action.strip():
            return self._blocked(
                None,
                "Action is missing or invalid.",
            )

        action = action.strip().lower()

        if action in self.INTERNAL_ACTIONS:
            return self._authorized(action)

        if action in {
            "open_android_application",
            "close_android_application",
        }:
            application = step.get("application")

            if not isinstance(application, str):
                return self._blocked(action, "Invalid Android application.")

            application = application.strip().lower()
            permission = self.ANDROID_ACTION_PERMISSIONS.get(
                (action, application)
            )

            if permission is None:
                return self._blocked(
                    action,
                    "Android application/action combination is not allowlisted.",
                )

            if self.security_manager.is_enabled(
                "external_application_access"
            ) is not True:
                return self._blocked(
                    action,
                    "Security permission denied: external_application_access",
                )

            if self.permission_manager.is_allowed(permission) is not True:
                return self._blocked(
                    action,
                    f"Permission denied: {permission}",
                )

            return self._authorized(action)
        policy = self.ACTION_POLICIES.get(action)

        if policy is None:
            return self._blocked(
                action,
                f"Unknown action is denied: {action}",
            )

        try:
            security_key = policy["security"]

            if self.security_manager.is_enabled(security_key) is not True:
                return self._blocked(
                    action,
                    f"Security permission denied: {security_key}",
                )

            required_permissions = list(policy["permissions"])

            if policy.get("dynamic_application_permission"):
                application = step.get("application")

                if not isinstance(application, str) or not application.strip():
                    return self._blocked(
                        action,
                        "Application name is missing or invalid.",
                    )

                required_permissions.append(application.strip())

            for permission in required_permissions:
                if self.permission_manager.is_allowed(permission) is not True:
                    return self._blocked(
                        action,
                        f"Permission denied: {permission}",
                    )

        except Exception:
            return self._blocked(
                action,
                "Authorization check failed safely.",
            )

        return self._authorized(action)

    def authorize_plan(self, plan):
        if not isinstance(plan, list) or not plan:
            return {
                "allowed": False,
                "status": "blocked",
                "action": None,
                "reason": "Plan must be a non-empty list.",
            }

        checked_steps = []

        for step in plan:
            result = self.authorize_step(step)
            checked_steps.append(result)

            if not result["allowed"]:
                return {
                    "allowed": False,
                    "status": "blocked",
                    "action": result["action"],
                    "reason": result["reason"],
                    "checked_steps": checked_steps,
                }

        return {
            "allowed": True,
            "status": "authorized",
            "action": None,
            "reason": "All plan actions are authorized.",
            "checked_steps": checked_steps,
        }

