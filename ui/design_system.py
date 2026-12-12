class StarVDesign:

    # =========================================================
    # APPLICATION
    # =========================================================

    APP_NAME = "StarV"

    # =========================================================
    # WINDOW
    # =========================================================

    WINDOW_WIDTH = 1400
    WINDOW_HEIGHT = 850

    # =========================================================
    # COLORS
    # =========================================================

    BACKGROUND = "#080B10"
    SIDEBAR = "#0D1117"
    PANEL = "#11161D"
    PANEL_LIGHT = "#171D26"

    BORDER = "#252C36"

    TEXT = "#F5F7FA"
    TEXT_SECONDARY = "#9AA4B2"
    TEXT_MUTED = "#687385"

    ACCENT = "#2F80FF"
    ACCENT_HOVER = "#4A94FF"

    SUCCESS = "#22C55E"
    WARNING = "#F59E0B"
    ERROR = "#EF4444"

    # =========================================================
    # FONT
    # =========================================================

    FONT = "Segoe UI"

    TITLE_SIZE = 26
    HEADING_SIZE = 20
    BODY_SIZE = 14
    SMALL_SIZE = 12

    # =========================================================
    # SIDEBAR
    # =========================================================

    SIDEBAR_WIDTH = 260

    SIDEBAR_ITEMS = [
        "New chat",
        "Projects"
    ]

    ACCOUNT_ITEMS = [
        "Profile",
        "Settings",
        "Sign out"
    ]

    # =========================================================
    # TOP NAVIGATION
    # =========================================================

    TOP_TABS = [
        "Chat",
        "Work"
    ]

    # =========================================================
    # QUICK ACTIONS
    # =========================================================

    QUICK_ACTIONS = [
        "Create an image or sticker",
        "Write or edit",
        "Search the web",
        "Analyze a file",
        "More"
    ]

    # =========================================================
    # SUGGESTION CARDS
    # =========================================================

    SUGGESTION_CARDS = [
        {
            "title": "Build something",
            "description": (
                "Create apps, websites, "
                "and more from your ideas."
            )
        },
        {
            "title": "Learn anything",
            "description": (
                "Get clear explanations "
                "and step-by-step guides."
            )
        },
        {
            "title": "Automate tasks",
            "description": (
                "Save time with smart "
                "automation."
            )
        },
        {
            "title": "Get ideas",
            "description": (
                "Brainstorm, plan, "
                "and explore new possibilities."
            )
        }
    ]

    # =========================================================
    # FOOTER
    # =========================================================

    FOOTER_TEXT = (
        "Personal-AI  â€¢  "
        "Built for a smarter you  â€¢  "
        "Safe  â€¢  "
        "Secure  â€¢  "
        "Always learning"
    )

    # =========================================================
    # DESIGN OPTIONS FOR GENERATED APPLICATIONS
    # =========================================================

    USER_DESIGN_OPTIONS = [
        "Modern",
        "Minimal",
        "Professional",
        "Dark",
        "Light",
        "Colorful",
        "Custom"
    ]

    # =========================================================
    # DEFAULT GENERATED-APP DESIGN
    # =========================================================

    DEFAULT_APP_DESIGN = {
        "theme": "user_selected",
        "layout": "user_selected",
        "color_scheme": "user_selected",
        "font": "user_selected",
        "navigation": "user_selected",
        "components": "user_selected",
        "animations": "user_selected"
    }

    # =========================================================
    # SECURITY
    # =========================================================

    SECURITY_DEFAULTS = {
        "permission_required": True,
        "build_approval_required": True,
        "external_application_access": False,
        "file_access": False,
        "code_execution": False,
        "computer_control": False
    }


PersonalAIDesign = StarVDesign
