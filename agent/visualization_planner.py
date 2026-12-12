class VisualizationPlanner:

    def create_visualization(self, project_plan):

        visualization = project_plan.get(
            "visualization",
            {}
        )

        if not visualization.get("enabled", False):
            return {
                "enabled": False,
                "type": None,
                "project": project_plan.get("project"),
                "screens": [],
                "components": [],
                "layout": {},
                "navigation": []
            }

        project_name = project_plan.get(
            "project"
        )

        screens = visualization.get(
            "screens",
            []
        )

        components = visualization.get(
            "components",
            []
        )

        # =====================================================
        # SCREEN DEFINITIONS
        # =====================================================

        screen_definitions = []

        for screen in screens:

            if screen == "login":

                screen_definitions.append({
                    "name": "login",
                    "title": "Login",
                    "position": {
                        "x": 0,
                        "y": 0,
                        "z": 0
                    },
                    "components": [
                        "username_input",
                        "password_input",
                        "login_button"
                    ]
                })

            elif screen == "dashboard":

                screen_definitions.append({
                    "name": "dashboard",
                    "title": project_name,
                    "position": {
                        "x": 0,
                        "y": 0,
                        "z": 0
                    },
                    "components": components
                })

            else:

                screen_definitions.append({
                    "name": screen,
                    "title": screen.replace(
                        "_",
                        " "
                    ).title(),
                    "position": {
                        "x": 0,
                        "y": 0,
                        "z": 0
                    },
                    "components": components
                })

        # =====================================================
        # LAYOUT
        # =====================================================

        layout = {
            "type": "dashboard",
            "width": 1200,
            "height": 800,
            "sidebar": True,
            "header": True,
            "content_area": True
        }

        # =====================================================
        # NAVIGATION
        # =====================================================

        navigation = []

        # Login → Dashboard
        if "login" in screens and "dashboard" in screens:

            navigation.append({
                "from": "login",
                "to": "dashboard",
                "action": "login"
            })

        # Dashboard → Application Screens
        if "dashboard" in screens:

            for screen in screens:

                if screen in ["login", "dashboard"]:
                    continue

                navigation.append({
                    "from": "dashboard",
                    "to": screen,
                    "action": "navigate"
                })

        # =====================================================
        # FINAL VISUALIZATION
        # =====================================================

        return {
            "enabled": True,
            "type": visualization.get(
                "type",
                "ui_preview"
            ),
            "project": project_name,
            "screens": screen_definitions,
            "components": components,
            "layout": layout,
            "navigation": navigation
        }


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    from agent.requirement_analyzer import RequirementAnalyzer
    from agent.project_planner import ProjectPlanner

    command = (
        "Create a Python Student Management "
        "application called StudentApp with "
        "login, student registration, marks, "
        "MySQL database and dashboard"
    )

    analyzer = RequirementAnalyzer()

    requirements = analyzer.analyze(
        command
    )

    planner = ProjectPlanner()

    project_plan = planner.create_plan(
        requirements
    )

    visualizer = VisualizationPlanner()

    visualization = visualizer.create_visualization(
        project_plan
    )

    print("VISUALIZATION PLAN")
    print("------------------")

    print(visualization)