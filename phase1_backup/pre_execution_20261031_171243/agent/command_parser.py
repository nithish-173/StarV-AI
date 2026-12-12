import re


class CommandParser:

    def parse(self, command):
        text = command.strip()

        # --------------------------------------------------
        # OPEN APPLICATION + TYPE
        # Example:
        # Open VS Code and type Hello World
        # --------------------------------------------------
        match = re.match(
            r"^open\s+(.+?)\s+and\s+type\s+(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "open_and_type",
                "application": match.group(1).strip(),
                "text": match.group(2).strip()
            }

        # --------------------------------------------------
        # CREATE PROJECT
        # Examples:
        # Create project StudentApp
        # Create a Python application called StudentApp
        # Create a React app called ShopApp
        # Create Node.js application called ServerApp
        # --------------------------------------------------

        # Normal project command
        match = re.match(
            r"^create\s+project\s+(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "create_project",
                "name": match.group(1).strip()
            }

        # Application / app command
        match = re.match(
            r"^create\s+(?:a\s+)?(.+?)\s+(?:application|app)\s+(?:called\s+)?(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "create_project",
                "name": match.group(2).strip()
            }

        # Website command
        match = re.match(
            r"^create\s+(?:a\s+)?(.+?)\s+website\s+(?:called\s+)?(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "create_project",
                "name": match.group(2).strip()
            }

        # --------------------------------------------------
        # CREATE FOLDER
        # --------------------------------------------------
        match = re.match(
            r"^create\s+folder\s+(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "create_folder",
                "path": match.group(1).strip()
            }

        # --------------------------------------------------
        # CREATE FILE
        # --------------------------------------------------
        match = re.match(
            r"^create\s+file\s+(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "create_file",
                "path": match.group(1).strip()
            }

        # --------------------------------------------------
        # WRITE FILE
        # --------------------------------------------------
        match = re.match(
            r"^write\s+file\s+(.+?)\s+with\s+(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "write_file",
                "path": match.group(1).strip(),
                "content": match.group(2).strip()
            }

        # --------------------------------------------------
        # READ FILE
        # --------------------------------------------------
        match = re.match(
            r"^read\s+file\s+(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "read_file",
                "path": match.group(1).strip()
            }

        # --------------------------------------------------
        # RUN PYTHON
        # --------------------------------------------------
        match = re.match(
            r"^run\s+python\s+(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "run_python",
                "path": match.group(1).strip()
            }

        # --------------------------------------------------
        # OPEN APPLICATION
        # --------------------------------------------------
        match = re.match(
            r"^open\s+(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "open_application",
                "application": match.group(1).strip()
            }

        # --------------------------------------------------
        # TYPE TEXT
        # --------------------------------------------------
        match = re.match(
            r"^type\s+(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "type_text",
                "text": match.group(1).strip()
            }

        # --------------------------------------------------
        # PRESS KEY
        # --------------------------------------------------
        match = re.match(
            r"^press\s+(.+)$",
            text,
            re.IGNORECASE
        )

        if match:
            return {
                "intent": "press_key",
                "key": match.group(1).strip()
            }

        # --------------------------------------------------
        # UNKNOWN
        # --------------------------------------------------
        return {
            "intent": "unknown",
            "command": text
        }


if __name__ == "__main__":

    parser = CommandParser()

    tests = [
        "Create project StudentApp",
        "Create a Python application called StudentApp",
        "Create a React app called ShopApp",
        "Create Node.js application called ServerApp",
        "Open VS Code",
        "Type Hello World",
        "Press enter"
    ]

    for test in tests:
        print(test)
        print(parser.parse(test))
        print()