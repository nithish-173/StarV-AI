import re


class ProjectTypeDetector:

    def detect(self, command):

        text = command.strip().lower()

        # Python
        if re.search(r"\bpython\b", text):
            return {
                "type": "python",
                "confidence": "high"
            }

        # React
        if re.search(r"\breact\b", text):
            return {
                "type": "react",
                "confidence": "high"
            }

        # Node.js
        if re.search(r"\b(node\.?js|node)\b", text):
            return {
                "type": "node",
                "confidence": "high"
            }

        # Java
        if re.search(r"\bjava\b", text):
            return {
                "type": "java",
                "confidence": "high"
            }

        # C++
        if re.search(r"\bc\+\+\b", text):
            return {
                "type": "cpp",
                "confidence": "high"
            }

        # C
        if re.search(r"\bc\b", text):
            return {
                "type": "c",
                "confidence": "medium"
            }

        # HTML / CSS website
        if (
            re.search(r"\bwebsite\b", text)
            or re.search(r"\bhtml\b", text)
            or re.search(r"\bcss\b", text)
        ):
            return {
                "type": "web",
                "confidence": "medium"
            }

        # Generic application
        return {
            "type": "generic",
            "confidence": "low"
        }


if __name__ == "__main__":

    detector = ProjectTypeDetector()

    tests = [
        "Create a Python application called StudentApp",
        "Create a React application called ShopApp",
        "Create a Node.js application called ServerApp",
        "Create a Java application called CollegeApp",
        "Create a website called Portfolio"
    ]

    for command in tests:

        result = detector.detect(command)

        print()
        print("Command:", command)
        print("Detected:", result)