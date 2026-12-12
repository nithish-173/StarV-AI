from pathlib import Path

from tools.file_manager import FileManager
from tools.project_type_detector import ProjectTypeDetector


class ProjectBuilder:

    def __init__(self, file_manager=None):

        self.file_manager = file_manager or FileManager()
        self.type_detector = ProjectTypeDetector()

    # =========================================================
    # CREATE PROJECT
    # =========================================================

    def create_project(self, project_name, project_type="generic"):

        project_name = project_name.strip()
        project_type = project_type.lower().strip()

        # -----------------------------------------------------
        # Detect type automatically if generic
        # -----------------------------------------------------

        if project_type == "generic":
            detected = self.type_detector.detect(project_name)
            project_type = detected["type"]

        # -----------------------------------------------------
        # Create project root
        # FileManager now creates projects on Desktop
        # -----------------------------------------------------

        result = self.file_manager.create_project(
            project_name
        )

        if result["status"] != "success":
            return result

        project_path = Path(result["path"])

        # -----------------------------------------------------
        # PROJECT STRUCTURE
        # -----------------------------------------------------

        folders = []
        files = {}

        # =====================================================
        # GENERIC
        # =====================================================

        if project_type == "generic":

            folders = [
                "src",
                "tests",
                "docs"
            ]

            files = {
                "README.md": f"# {project_name}\n",
                ".gitignore": ""
            }

        # =====================================================
        # PYTHON
        # =====================================================

        elif project_type == "python":

            folders = [
                "src",
                "tests",
                "docs"
            ]

            files = {
                "src/main.py":
                    'def main():\n'
                    '    print("Hello from StarV")\n'
                    '\n'
                    '\n'
                    'if __name__ == "__main__":\n'
                    '    main()\n',

                "tests/test_main.py":
                    'def test_example():\n'
                    '    assert True\n',

                "requirements.txt":
                    "",

                "README.md":
                    f"# {project_name}\n",

                ".gitignore":
                    "__pycache__/\n"
                    "*.pyc\n"
                    ".venv/\n"
                    "venv/\n"
            }

        # =====================================================
        # REACT
        # =====================================================

        elif project_type == "react":

            folders = [
                "src",
                "public",
                "tests",
                "docs"
            ]

            files = {
                "src/App.jsx":
                    f"""function App() {{
    return (
        <div>
            <h1>{project_name}</h1>
        </div>
    );
}}

export default App;
""",

                "src/main.jsx":
                    """import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";

ReactDOM.createRoot(
    document.getElementById("root")
).render(
    <React.StrictMode>
        <App />
    </React.StrictMode>
);
""",

                "index.html":
                    f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>{project_name}</title>
</head>

<body>

    <div id="root"></div>

    <script type="module" src="/src/main.jsx"></script>

</body>
</html>
""",

                "package.json":
                    f"""{{
  "name": "{project_name.lower().replace(" ", "-")}",
  "version": "1.0.0",
  "private": true,
  "scripts": {{
    "dev": "vite",
    "build": "vite",
    "test": "echo \\"No tests configured\\""
  }}
}}
""",

                "README.md":
                    f"# {project_name}\n",

                ".gitignore":
                    "node_modules/\n"
                    "dist/\n"
                    ".env\n"
            }

        # =====================================================
        # NODE.JS
        # =====================================================

        elif project_type == "node":

            folders = [
                "src",
                "tests",
                "docs"
            ]

            files = {
                "src/index.js":
                    f'console.log("Hello from {project_name}");\n',

                "tests/test.js":
                    'console.log("Test placeholder");\n',

                "package.json":
                    f"""{{
  "name": "{project_name.lower().replace(" ", "-")}",
  "version": "1.0.0",
  "main": "src/index.js",
  "scripts": {{
    "start": "node src/index.js",
    "test": "node tests/test.js"
  }}
}}
""",

                "README.md":
                    f"# {project_name}\n",

                ".gitignore":
                    "node_modules/\n"
                    ".env\n"
            }

        # =====================================================
        # JAVA
        # =====================================================

        elif project_type == "java":

            folders = [
                "src",
                "tests",
                "docs"
            ]

            files = {
                "src/Main.java":
                    f"""public class Main {{

    public static void main(String[] args) {{

        System.out.println(
            "Hello from {project_name}"
        );

    }}

}}
""",

                "README.md":
                    f"# {project_name}\n",

                ".gitignore":
                    "*.class\n"
                    "out/\n"
            }

        # =====================================================
        # C++
        # =====================================================

        elif project_type == "cpp":

            folders = [
                "src",
                "tests",
                "docs"
            ]

            files = {
                "src/main.cpp":
                    f"""#include <iostream>

int main() {{

    std::cout
        << "Hello from {project_name}"
        << std::endl;

    return 0;
}}
""",

                "README.md":
                    f"# {project_name}\n",

                ".gitignore":
                    "*.exe\n"
                    "*.out\n"
                    "build/\n"
            }

        # =====================================================
        # C
        # =====================================================

        elif project_type == "c":

            folders = [
                "src",
                "tests",
                "docs"
            ]

            files = {
                "src/main.c":
                    f"""#include <stdio.h>

int main() {{

    printf(
        "Hello from {project_name}\\n"
    );

    return 0;
}}
""",

                "README.md":
                    f"# {project_name}\n",

                ".gitignore":
                    "*.exe\n"
                    "*.out\n"
                    "build/\n"
            }

        # =====================================================
        # WEB
        # =====================================================

        elif project_type == "web":

            folders = [
                "css",
                "js",
                "images",
                "tests",
                "docs"
            ]

            files = {
                "index.html":
                    f"""<!DOCTYPE html>

<html lang="en">

<head>

    <meta charset="UTF-8">

    <meta
        name="viewport"
        content="width=device-width, initial-scale=1.0"
    >

    <title>{project_name}</title>

    <link
        rel="stylesheet"
        href="css/style.css"
    >

</head>

<body>

    <h1>{project_name}</h1>

    <script src="js/main.js"></script>

</body>

</html>
""",

                "css/style.css":
                    """body {
    font-family: Arial, sans-serif;
}
""",

                "js/main.js":
                    'console.log("Application started");\n',

                "README.md":
                    f"# {project_name}\n",

                ".gitignore":
                    ""
            }

        # =====================================================
        # UNSUPPORTED TYPE
        # =====================================================

        else:

            return {
                "status": "error",
                "action": "project_builder",
                "message":
                    f"Unsupported project type: {project_type}"
            }

        # =====================================================
        # CREATE FOLDERS
        # =====================================================

        try:

            for folder in folders:

                folder_path = (
                    project_path / folder
                )

                folder_path.mkdir(
                    parents=True,
                    exist_ok=True
                )

            # -------------------------------------------------
            # CREATE FILES
            # -------------------------------------------------

            for filename, content in files.items():

                file_path = (
                    project_path / filename
                )

                file_path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                file_path.write_text(
                    content,
                    encoding="utf-8"
                )

        except Exception as error:

            return {
                "status": "error",
                "action": "project_builder",
                "message": str(error),
                "path": str(project_path)
            }

        # =====================================================
        # SUCCESS
        # =====================================================

        return {
            "status": "success",
            "action": "project_builder",
            "name": project_name,
            "type": project_type,
            "path": str(project_path),
            "message":
                f"{project_type} project "
                f"'{project_name}' structure "
                f"created successfully."
        }


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    builder = ProjectBuilder()

    result = builder.create_project(
        "Builder_Test_Project",
        "python"
    )

    print(result)