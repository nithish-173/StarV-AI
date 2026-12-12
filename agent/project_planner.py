class ProjectPlanner:

    def create_plan(self, requirements):

        project_name = requirements.get(
            "application_name"
        )

        technology = requirements.get(
            "technology"
        )

        features = requirements.get(
            "features",
            []
        )

        database = requirements.get(
            "database"
        )

        ui = requirements.get(
            "ui"
        )

        # =====================================================
        # BASE PLAN
        # =====================================================

        plan = {
            "project": project_name,
            "technology": technology,
            "database": database,
            "ui": ui,
            "features": features,
            "folders": [
                "src",
                "tests",
                "docs"
            ],
            "modules": [],
            "screens": [],
            "visualization": {
                "enabled": False,
                "type": None,
                "screens": [],
                "components": []
            }
        }

        # =====================================================
        # MODULES
        # =====================================================

        for feature in features:

            module_name = feature.replace(
                " ",
                "_"
            )

            if module_name not in plan["modules"]:

                plan["modules"].append(
                    module_name
                )

        # =====================================================
        # BASE SCREENS
        # =====================================================

        if "login" in features:

            plan["screens"].append(
                "login"
            )

        if ui == "dashboard":

            plan["screens"].append(
                "dashboard"
            )

        # =====================================================
        # FEATURE → SCREEN MAPPING
        # =====================================================

        feature_screen_map = {

            "student management":
                "students",

            "marks management":
                "marks",

            "attendance management":
                "attendance",

            "reports":
                "reports",

            "payment management":
                "payments",

            "notifications":
                "notifications",

            "search":
                "search",

            "chat":
                "chat"
        }

        for feature, screen in feature_screen_map.items():

            if feature in features:

                if screen not in plan["screens"]:

                    plan["screens"].append(
                        screen
                    )

        # =====================================================
        # VISUALIZATION
        # =====================================================

        if ui == "dashboard":

            plan["visualization"] = {
                "enabled": True,
                "type": "3d_ui_preview",
                "screens": plan["screens"],
                "components": [
                    "navigation",
                    "cards",
                    "tables",
                    "charts",
                    "buttons",
                    "forms"
                ]
            }

        elif ui == "web":

            plan["visualization"] = {
                "enabled": True,
                "type": "ui_preview",
                "screens": plan["screens"],
                "components": [
                    "navigation",
                    "content",
                    "buttons",
                    "forms"
                ]
            }

        return plan


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    from agent.requirement_analyzer import RequirementAnalyzer

    analyzer = RequirementAnalyzer()

    command = (
        "Create a Python Student Management "
        "application called StudentApp with "
        "login, student registration, marks, "
        "MySQL database and dashboard"
    )

    requirements = analyzer.analyze(
        command
    )

    planner = ProjectPlanner()

    plan = planner.create_plan(
        requirements
    )

    print("PROJECT PLAN")
    print("------------")

    print(plan)