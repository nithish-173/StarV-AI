import re


class RequirementAnalyzer:

    def analyze(self, command):

        text = command.strip()

        result = {
            "application_name": None,
            "technology": None,
            "features": [],
            "database": None,
            "ui": None,
            "raw_request": text
        }

        # =====================================================
        # APPLICATION NAME
        # =====================================================

        name_patterns = [
            r"(?:application|app|project)\s+(?:called|named)\s+([A-Za-z0-9_-]+)",
            r"create\s+(?:a\s+)?(?:application|app|project)\s+([A-Za-z0-9_-]+)"
        ]

        for pattern in name_patterns:

            match = re.search(
                pattern,
                text,
                re.IGNORECASE
            )

            if match:
                result["application_name"] = (
                    match.group(1).strip()
                )
                break

        # =====================================================
        # TECHNOLOGY
        # =====================================================

        technologies = [
            "python",
            "react",
            "node.js",
            "node",
            "java",
            "c++",
            "c",
            "html",
            "javascript"
        ]

        lower_text = text.lower()

        for technology in technologies:

            if technology in lower_text:

                result["technology"] = technology
                break

        # =====================================================
        # DATABASE
        # =====================================================

        databases = [
            "mysql",
            "mongodb",
            "postgresql",
            "sqlite",
            "firebase"
        ]

        for database in databases:

            if database in lower_text:

                result["database"] = database
                break

        # =====================================================
        # UI
        # =====================================================

        if "dashboard" in lower_text:
            result["ui"] = "dashboard"

        elif "web app" in lower_text or "website" in lower_text:
            result["ui"] = "web"

        elif "gui" in lower_text:
            result["ui"] = "desktop"

        # =====================================================
        # FEATURES
        # =====================================================

        feature_keywords = {
            "login": "login",
            "registration": "registration",
            "register": "registration",
            "authentication": "authentication",
            "student": "student management",
            "marks": "marks management",
            "attendance": "attendance management",
            "payment": "payment management",
            "search": "search",
            "report": "reports",
            "dashboard": "dashboard",
            "notification": "notifications",
            "chat": "chat",
            "voice": "voice interaction"
        }

        for keyword, feature in feature_keywords.items():

            if keyword in lower_text:

                if feature not in result["features"]:
                    result["features"].append(feature)

        return result


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    analyzer = RequirementAnalyzer()

    command = (
        "Create a Python Student Management "
        "application called StudentApp with "
        "login, student registration, marks, "
        "MySQL database and dashboard"
    )

    result = analyzer.analyze(command)

    print("REQUIREMENT ANALYSIS")
    print("--------------------")

    print(result)