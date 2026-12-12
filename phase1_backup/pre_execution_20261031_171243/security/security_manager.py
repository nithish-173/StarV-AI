import json
from pathlib import Path


class SecurityManager:

    def __init__(self):
        self.security_file = Path(__file__).parent / "security_settings.json"
        self.settings = self._load()

    def _load(self):
        if not self.security_file.exists():
            settings = {
                "computer_control": False,
                "file_access": False,
                "code_execution": False,
                "external_application_access": False,
                "build_approval_required": True,
            }
            self._save(settings)
            return settings

        with open(self.security_file, "r", encoding="utf-8") as file:
            return json.load(file)

    def _save(self, settings=None):
        if settings is None:
            settings = self.settings

        with open(self.security_file, "w", encoding="utf-8") as file:
            json.dump(settings, file, indent=4)

    def is_enabled(self, permission):
        return self.settings.get(permission, False)

    def enable(self, permission):
        self.settings[permission] = True
        self._save()

    def disable(self, permission):
        self.settings[permission] = False
        self._save()

    def get_settings(self):
        return self.settings.copy()