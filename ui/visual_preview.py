import tkinter as tk


class VisualPreview:

    def __init__(self, visualization):

        self.visualization = visualization

        self.root = tk.Tk()

        self.root.title(
            f"{visualization.get('project', 'Application')} - Preview"
        )

        self.root.geometry("1200x800")

        self.current_screen = None

        self.build_interface()

    # =========================================================
    # BUILD INTERFACE
    # =========================================================

    def build_interface(self):

        # -----------------------------------------------------
        # HEADER
        # -----------------------------------------------------

        header = tk.Frame(
            self.root,
            height=60
        )

        header.pack(
            side="top",
            fill="x"
        )

        title = tk.Label(
            header,
            text=(
                f"{self.visualization.get('project', 'Application')} "
                "— Interactive Preview"
            ),
            font=("Arial", 20, "bold")
        )

        title.pack(
            pady=15
        )

        # -----------------------------------------------------
        # MAIN AREA
        # -----------------------------------------------------

        main = tk.Frame(
            self.root
        )

        main.pack(
            fill="both",
            expand=True
        )

        # -----------------------------------------------------
        # SIDEBAR
        # -----------------------------------------------------

        self.sidebar = tk.Frame(
            main,
            width=220
        )

        self.sidebar.pack(
            side="left",
            fill="y"
        )

        self.sidebar.pack_propagate(False)

        sidebar_title = tk.Label(
            self.sidebar,
            text="Screens",
            font=("Arial", 14, "bold")
        )

        sidebar_title.pack(
            pady=15
        )

        # -----------------------------------------------------
        # PREVIEW AREA
        # -----------------------------------------------------

        self.preview = tk.Frame(
            main,
            relief="solid",
            borderwidth=1
        )

        self.preview.pack(
            side="right",
            fill="both",
            expand=True,
            padx=20,
            pady=20
        )

        self.build_sidebar()

        screens = self.visualization.get(
            "screens",
            []
        )

        if screens:
            self.show_screen(
                screens[0]
            )

    # =========================================================
    # BUILD SIDEBAR
    # =========================================================

    def build_sidebar(self):

        screens = self.visualization.get(
            "screens",
            []
        )

        for screen in screens:

            button = tk.Button(
                self.sidebar,
                text=screen.get(
                    "title",
                    screen.get("name", "")
                ),
                width=20,
                command=lambda s=screen:
                    self.show_screen(s)
            )

            button.pack(
                pady=5
            )

    # =========================================================
    # SHOW SCREEN
    # =========================================================

    def show_screen(self, screen):

        self.current_screen = screen

        for widget in self.preview.winfo_children():
            widget.destroy()

        # -----------------------------------------------------
        # SCREEN TITLE
        # -----------------------------------------------------

        title = tk.Label(
            self.preview,
            text=screen.get(
                "title",
                "Preview"
            ),
            font=("Arial", 24, "bold")
        )

        title.pack(
            pady=20
        )

        # -----------------------------------------------------
        # COMPONENTS
        # -----------------------------------------------------

        components = screen.get(
            "components",
            []
        )

        for component in components:

            self.create_component(
                component
            )

        # -----------------------------------------------------
        # NAVIGATION
        # -----------------------------------------------------

        self.create_navigation(
            screen.get("name")
        )

    # =========================================================
    # CREATE COMPONENT
    # =========================================================

    def create_component(self, component):

        component_name = component.replace(
            "_",
            " "
        ).title()

        # -----------------------------------------------------
        # INPUT
        # -----------------------------------------------------

        if "input" in component:

            frame = tk.Frame(
                self.preview
            )

            frame.pack(
                pady=8
            )

            label = tk.Label(
                frame,
                text=component_name
            )

            label.pack()

            entry = tk.Entry(
                frame,
                width=35
            )

            entry.pack()

        # -----------------------------------------------------
        # LOGIN BUTTON
        # -----------------------------------------------------

        elif component == "login_button":

            button = tk.Button(
                self.preview,
                text="Login",
                width=25,
                command=lambda:
                    self.navigate_to("dashboard")
            )

            button.pack(
                pady=12
            )

        # -----------------------------------------------------
        # NORMAL BUTTON
        # -----------------------------------------------------

        elif "button" in component:

            button = tk.Button(
                self.preview,
                text=component_name,
                width=25
            )

            button.pack(
                pady=10
            )

        # -----------------------------------------------------
        # CARDS
        # -----------------------------------------------------

        elif component == "cards":

            card_frame = tk.Frame(
                self.preview
            )

            card_frame.pack(
                pady=20
            )

            for index in range(4):

                card = tk.Label(
                    card_frame,
                    text=f"Card {index + 1}",
                    relief="solid",
                    width=15,
                    height=5
                )

                card.grid(
                    row=0,
                    column=index,
                    padx=5
                )

        # -----------------------------------------------------
        # TABLE
        # -----------------------------------------------------

        elif component == "tables":

            table = tk.Label(
                self.preview,
                text=(
                    "Students / Data Table\n\n"
                    "Name        Mark        Status\n"
                    "--------------------------------\n"
                    "Student 1    85          Pass\n"
                    "Student 2    72          Pass\n"
                    "Student 3    45          Fail"
                ),
                relief="solid",
                width=60,
                height=8,
                justify="left"
            )

            table.pack(
                pady=15
            )

        # -----------------------------------------------------
        # CHART
        # -----------------------------------------------------

        elif component == "charts":

            chart = tk.Label(
                self.preview,
                text=(
                    "           CHART PREVIEW\n\n"
                    "90 | █████████\n"
                    "80 | ████████\n"
                    "70 | ███████\n"
                    "60 | ██████\n"
                    "50 | █████"
                ),
                relief="solid",
                width=40,
                height=10,
                justify="left"
            )

            chart.pack(
                pady=15
            )

        # -----------------------------------------------------
        # NAVIGATION
        # -----------------------------------------------------

        elif component == "navigation":

            navigation = tk.Label(
                self.preview,
                text="Navigation / Sidebar",
                relief="solid",
                width=30
            )

            navigation.pack(
                pady=10
            )

        # -----------------------------------------------------
        # FORMS
        # -----------------------------------------------------

        elif component == "forms":

            form = tk.Label(
                self.preview,
                text="Form Preview",
                relief="solid",
                width=30,
                height=4
            )

            form.pack(
                pady=10
            )

        # -----------------------------------------------------
        # OTHER COMPONENT
        # -----------------------------------------------------

        else:

            component_label = tk.Label(
                self.preview,
                text=component_name,
                relief="solid",
                width=30
            )

            component_label.pack(
                pady=5
            )

    # =========================================================
    # CREATE NAVIGATION
    # =========================================================

    def create_navigation(self, current_screen):

        navigation = self.visualization.get(
            "navigation",
            []
        )

        targets = []

        for route in navigation:

            if route.get("from") == current_screen:

                target = route.get("to")

                if target not in targets:

                    targets.append(
                        target
                    )

        if not targets:
            return

        navigation_frame = tk.Frame(
            self.preview
        )

        navigation_frame.pack(
            pady=20
        )

        navigation_title = tk.Label(
            navigation_frame,
            text="Navigation"
        )

        navigation_title.pack(
            pady=5
        )

        for target in targets:

            button = tk.Button(
                navigation_frame,
                text=f"Open {target.title()}",
                width=25,
                command=lambda t=target:
                    self.navigate_to(t)
            )

            button.pack(
                pady=5
            )

    # =========================================================
    # NAVIGATE
    # =========================================================

    def navigate_to(self, screen_name):

        screens = self.visualization.get(
            "screens",
            []
        )

        for screen in screens:

            if screen.get("name") == screen_name:

                self.show_screen(
                    screen
                )

                return

    # =========================================================
    # RUN
    # =========================================================

    def run(self):

        self.root.mainloop()


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    from agent.requirement_analyzer import RequirementAnalyzer
    from agent.project_planner import ProjectPlanner
    from agent.visualization_planner import VisualizationPlanner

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

    visualization_planner = VisualizationPlanner()

    visualization = (
        visualization_planner.create_visualization(
            project_plan
        )
    )

    preview = VisualPreview(
        visualization
    )

    preview.run()