from pathlib import Path


class FileManager:

    def __init__(self):
        # Personal-AI/tools/file_manager.py
        # Personal-AI folder itself
        self.personal_ai_root = Path(__file__).resolve().parents[1]

        # User Desktop
        self.desktop_root = Path.home() / "Desktop"

    # =========================================================
    # SAFE PERSONAL-AI PATH
    # =========================================================

    def _safe_personal_ai_path(self, path):

        requested_path = Path(path)

        if requested_path.is_absolute():
            target = requested_path.resolve()
        else:
            target = (
                self.personal_ai_root / requested_path
            ).resolve()

        try:
            target.relative_to(self.personal_ai_root)
        except ValueError:
            raise PermissionError(
                "Access denied: path is outside Personal-AI."
            )

        return target

    # =========================================================
    # SAFE DESKTOP PROJECT PATH
    # =========================================================

    def _safe_desktop_project_path(self, path):

        requested_path = Path(path)

        if requested_path.is_absolute():
            target = requested_path.resolve()
        else:
            target = (
                self.desktop_root / requested_path
            ).resolve()

        try:
            target.relative_to(self.desktop_root)
        except ValueError:
            raise PermissionError(
                "Access denied: path is outside Desktop."
            )

        return target

    # =========================================================
    # CREATE PROJECT
    # =========================================================

    def create_project(self, name):

        try:
            target = self._safe_desktop_project_path(name)

            if target.exists():
                return {
                    "status": "error",
                    "action": "create_project",
                    "message": "Project already exists.",
                    "path": str(target)
                }

            target.mkdir(
                parents=True,
                exist_ok=False
            )

            return {
                "status": "success",
                "action": "create_project",
                "name": name,
                "path": str(target),
                "message": f"Project '{name}' created successfully."
            }

        except Exception as error:

            return {
                "status": "error",
                "action": "create_project",
                "message": str(error)
            }

    # =========================================================
    # CREATE FOLDER
    # =========================================================

    def create_folder(self, path):

        try:
            target = self._safe_personal_ai_path(path)

            target.mkdir(
                parents=True,
                exist_ok=True
            )

            return {
                "status": "success",
                "action": "create_folder",
                "path": str(target)
            }

        except Exception as error:

            return {
                "status": "error",
                "action": "create_folder",
                "message": str(error)
            }

    # =========================================================
    # CREATE FILE
    # =========================================================

    def create_file(self, path):

        try:
            target = self._safe_personal_ai_path(path)

            target.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            if target.exists():
                return {
                    "status": "error",
                    "action": "create_file",
                    "message": "File already exists."
                }

            target.touch()

            return {
                "status": "success",
                "action": "create_file",
                "path": str(target)
            }

        except Exception as error:

            return {
                "status": "error",
                "action": "create_file",
                "message": str(error)
            }

    # =========================================================
    # WRITE FILE
    # =========================================================

    def write_file(self, path, content):

        try:
            target = self._safe_personal_ai_path(path)

            target.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            target.write_text(
                content,
                encoding="utf-8"
            )

            return {
                "status": "success",
                "action": "write_file",
                "path": str(target)
            }

        except Exception as error:

            return {
                "status": "error",
                "action": "write_file",
                "message": str(error)
            }

    # =========================================================
    # READ FILE
    # =========================================================

    def read_file(self, path):

        try:
            target = self._safe_personal_ai_path(path)

            if not target.exists():

                return {
                    "status": "error",
                    "action": "read_file",
                    "message": "File does not exist."
                }

            content = target.read_text(
                encoding="utf-8"
            )

            return {
                "status": "success",
                "action": "read_file",
                "path": str(target),
                "content": content
            }

        except Exception as error:

            return {
                "status": "error",
                "action": "read_file",
                "message": str(error)
            }


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    manager = FileManager()

    print("FILE MANAGER TEST")
    print("-----------------")

    print(
        "StarV:",
        manager.personal_ai_root
    )

    print(
        "Desktop:",
        manager.desktop_root
    )

    # CREATE PROJECT TEST
    result = manager.create_project(
        "my_app"
    )
    print(result)