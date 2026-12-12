from pathlib import Path


class DesktopWorkspace:

    def __init__(self):
        self.desktop = Path.home() / "Desktop"

    def get_desktop(self):
        return self.desktop

    def get_project_path(self, project_name):
        project_name = project_name.strip()

        if not project_name:
            raise ValueError("Project name cannot be empty.")

        # Prevent path traversal
        if (
            "/" in project_name
            or "\\" in project_name
            or ".." in project_name
        ):
            raise PermissionError(
                "Invalid project name."
            )

        return self.desktop / project_name

    def project_exists(self, project_name):
        project_path = self.get_project_path(project_name)
        return project_path.exists()


if __name__ == "__main__":

    workspace = DesktopWorkspace()

    print("DESKTOP WORKSPACE")
    print("-----------------")

    print(
        "Desktop:",
        workspace.get_desktop()
    )

    print(
        "StudentApp:",
        workspace.get_project_path(
            "StudentApp"
        )
    )

    print(
        "Exists:",
        workspace.project_exists(
            "StudentApp"
        )
    )