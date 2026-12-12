import tkinter as tk

from ai_core.personal_ai import StarV
from orchestrator import JarvisOrchestrator
from permissions.permission_manager import PermissionManager
from agent.agent import StarVAgent
from ui.design_system import StarVDesign


class StarVGUI:

    def __init__(self, current_user=None):

        self.design = StarVDesign()
        self.current_user = current_user or {}

        self.root = tk.Tk()
        self.root.title(self.design.APP_NAME)

        self.root.geometry(
            f"{self.design.WINDOW_WIDTH}x"
            f"{self.design.WINDOW_HEIGHT}"
        )

        self.root.minsize(1100, 700)
        self.root.configure(
            bg=self.design.BACKGROUND
        )

        # =====================================================
        # STARV AI
        # =====================================================

        self.ai = StarV()

        self.permission_manager = self.ai.permissions
        self.agent = self.ai.agent

        self.jarvis = JarvisOrchestrator(
            ai=self.ai,
            agent=self.agent
        )

        # =====================================================
        # STATE
        # =====================================================

        self.current_tab = "Chat"
        self.account_open = False

        # Chat history: list of (sender, message) tuples
        self.chat_history = []

        # Whether the chat view (vs. welcome screen) is active
        self._chat_active = False

        # =====================================================
        # BUILD UI
        # =====================================================

        self.build_interface()

    # =========================================================
    # MAIN INTERFACE
    # =========================================================

    def build_interface(self):

        self.root.grid_rowconfigure(
            0,
            weight=1
        )

        self.root.grid_columnconfigure(
            1,
            weight=1
        )

        # Sidebar
        self.build_sidebar()

        # Main area
        self.main_area = tk.Frame(
            self.root,
            bg=self.design.BACKGROUND
        )

        self.main_area.grid(
            row=0,
            column=1,
            sticky="nsew"
        )

        self.main_area.grid_rowconfigure(
            1,
            weight=1
        )

        self.main_area.grid_columnconfigure(
            0,
            weight=1
        )

        # Top bar
        self.build_topbar()

        # Workspace (holds either welcome or chat view)
        self.workspace = tk.Frame(
            self.main_area,
            bg=self.design.BACKGROUND
        )

        self.workspace.grid(
            row=1,
            column=0,
            sticky="nsew"
        )

        self.workspace.grid_rowconfigure(0, weight=1)
        self.workspace.grid_columnconfigure(0, weight=1)

        # Show welcome screen initially
        self._show_welcome_screen()

    # =========================================================
    # SIDEBAR
    # =========================================================

    def build_sidebar(self):

        self.sidebar = tk.Frame(
            self.root,
            bg=self.design.SIDEBAR,
            width=self.design.SIDEBAR_WIDTH
        )

        self.sidebar.grid(
            row=0,
            column=0,
            sticky="ns"
        )

        self.sidebar.grid_propagate(False)

        # -----------------------------------------------------
        # Logo
        # -----------------------------------------------------

        logo_frame = tk.Frame(
            self.sidebar,
            bg=self.design.SIDEBAR
        )

        logo_frame.pack(
            fill="x",
            padx=18,
            pady=(18, 12)
        )

        logo = tk.Label(
            logo_frame,
            text="â—‰",
            fg=self.design.ACCENT,
            bg=self.design.SIDEBAR,
            font=(self.design.FONT, 25, "bold")
        )

        logo.pack(
            side="left"
        )

        title = tk.Label(
            logo_frame,
            text="Personal-AI",
            fg=self.design.TEXT,
            bg=self.design.SIDEBAR,
            font=(
                self.design.FONT,
                16,
                "bold"
            )
        )

        title.pack(
            side="left",
            padx=10
        )

        # -----------------------------------------------------
        # Search / Sidebar controls
        # -----------------------------------------------------

        controls = tk.Frame(
            self.sidebar,
            bg=self.design.SIDEBAR
        )

        controls.pack(
            fill="x",
            padx=18,
            pady=5
        )

        search = tk.Button(
            controls,
            text="âŒ•",
            command=self.search_action,
            fg=self.design.TEXT,
            bg=self.design.SIDEBAR,
            activebackground=self.design.PANEL,
            activeforeground=self.design.TEXT,
            borderwidth=0,
            font=(self.design.FONT, 18)
        )

        search.pack(
            side="left"
        )

        # -----------------------------------------------------
        # Main navigation
        # -----------------------------------------------------

        self.sidebar_buttons = {}

        for item in self.design.SIDEBAR_ITEMS:

            button = tk.Button(
                self.sidebar,
                text=f"   {item}",
                anchor="w",
                command=lambda value=item:
                    self.sidebar_action(value),
                fg=self.design.TEXT,
                bg=self.design.SIDEBAR,
                activebackground=self.design.PANEL_LIGHT,
                activeforeground=self.design.TEXT,
                borderwidth=0,
                relief="flat",
                font=(
                    self.design.FONT,
                    11
                ),
                padx=12,
                pady=10
            )

            button.pack(
                fill="x",
                padx=10,
                pady=1
            )

            self.sidebar_buttons[item] = button

        # -----------------------------------------------------
        # Recent
        # -----------------------------------------------------

        recent_title = tk.Label(
            self.sidebar,
            text="Recents  â€º",
            anchor="w",
            fg=self.design.TEXT_SECONDARY,
            bg=self.design.SIDEBAR,
            font=(
                self.design.FONT,
                10,
                "bold"
            )
        )

        recent_title.pack(
            fill="x",
            padx=20,
            pady=(20, 8)
        )

        recent = tk.Button(
            self.sidebar,
            text="  â—‰   New conversation",
            anchor="w",
            command=self.new_chat,
            fg=self.design.TEXT,
            bg=self.design.PANEL,
            activebackground=self.design.PANEL_LIGHT,
            activeforeground=self.design.TEXT,
            borderwidth=0,
            font=(
                self.design.FONT,
                10
            ),
            padx=10,
            pady=12
        )

        recent.pack(
            fill="x",
            padx=10
        )

        # -----------------------------------------------------
        # Account section
        # -----------------------------------------------------

        account_frame = tk.Frame(
            self.sidebar,
            bg=self.design.SIDEBAR
        )

        account_frame.pack(
            side="bottom",
            fill="x",
            padx=10,
            pady=10
        )

        user_name = self.current_user.get(
            "name",
            "Personal Account"
        )

        account_initials = "".join(
            part[0]
            for part in user_name.split()
            if part
        )[:2].upper()

        account_button = tk.Button(
            account_frame,
            text=f"  {account_initials}   {user_name}   â€º",
            anchor="w",
            command=self.toggle_account,
            fg=self.design.TEXT,
            bg=self.design.PANEL,
            activebackground=self.design.PANEL_LIGHT,
            activeforeground=self.design.TEXT,
            borderwidth=0,
            font=(
                self.design.FONT,
                10,
                "bold"
            ),
            padx=10,
            pady=12
        )

        account_button.pack(
            fill="x"
        )

        status = tk.Label(
            account_frame,
            text="â—  Personal-AI\n    Ready to assist you",
            anchor="w",
            justify="left",
            fg=self.design.SUCCESS,
            bg=self.design.SIDEBAR,
            font=(
                self.design.FONT,
                9
            )
        )

        status.pack(
            fill="x",
            padx=12,
            pady=(10, 0)
        )

    # =========================================================
    # TOP BAR
    # =========================================================

    def build_topbar(self):

        topbar = tk.Frame(
            self.main_area,
            bg=self.design.BACKGROUND,
            height=65
        )

        topbar.grid(
            row=0,
            column=0,
            sticky="ew"
        )

        # -----------------------------------------------------
        # Chat title
        # -----------------------------------------------------

        chat_title = tk.Label(
            topbar,
            text="Personal-AI",
            bg=self.design.BACKGROUND,
            fg=self.design.TEXT,
            font=(self.design.FONT, 14, "bold")
        )

        chat_title.pack(
            side="left",
            padx=20,
            pady=15
        )
        # -----------------------------------------------------
        # Security
        # -----------------------------------------------------

        security = tk.Button(
            topbar,
            text="â™¢",
            command=self.show_security,
            bg=self.design.BACKGROUND,
            fg=self.design.TEXT,
            activebackground=self.design.PANEL,
            activeforeground=self.design.TEXT,
            borderwidth=0,
            font=(
                self.design.FONT,
                20
            )
        )

        security.pack(
            side="right",
            padx=10
        )

        # -----------------------------------------------------
        # Theme
        # -----------------------------------------------------

        theme = tk.Button(
            topbar,
            text="â˜¼",
            command=self.toggle_theme,
            bg=self.design.BACKGROUND,
            fg=self.design.TEXT,
            activebackground=self.design.PANEL,
            activeforeground=self.design.TEXT,
            borderwidth=0,
            font=(
                self.design.FONT,
                18
            )
        )

        theme.pack(
            side="right",
            padx=10
        )

        # -----------------------------------------------------
        # Account
        # -----------------------------------------------------

        user_name = self.current_user.get(
            "name",
            "User"
        )

        account_initials = "".join(
            part[0]
            for part in user_name.split()
            if part
        )[:2].upper()

        account = tk.Button(
            topbar,
            text=account_initials,
            command=self.toggle_account,
            bg=self.design.ACCENT,
            fg="white",
            activebackground=self.design.ACCENT_HOVER,
            activeforeground="white",
            borderwidth=0,
            width=4,
            height=2,
            font=(
                self.design.FONT,
                10,
                "bold"
            )
        )

        account.pack(
            side="right",
            padx=15
        )

    # =========================================================
    # WELCOME SCREEN
    # =========================================================

    def _show_welcome_screen(self):
        """Build the landing/welcome screen inside self.workspace."""

        self._chat_active = False

        # Clear any existing children of workspace
        for child in self.workspace.winfo_children():
            child.destroy()

        self.workspace.grid_rowconfigure(0, weight=1)
        self.workspace.grid_columnconfigure(0, weight=1)

        # Outer scrollable container so prompt stays visible on resize
        welcome_frame = tk.Frame(
            self.workspace,
            bg=self.design.BACKGROUND
        )

        welcome_frame.grid(row=0, column=0, sticky="nsew")
        welcome_frame.grid_rowconfigure(0, weight=1)
        welcome_frame.grid_columnconfigure(0, weight=1)

        # Center content
        center = tk.Frame(
            welcome_frame,
            bg=self.design.BACKGROUND
        )

        center.place(
            relx=0.5,
            rely=0.43,
            anchor="center",
            relwidth=0.78
        )

        # Brain logo
        brain = tk.Label(
            center,
            text="â—‰",
            fg=self.design.ACCENT,
            bg=self.design.BACKGROUND,
            font=(
                self.design.FONT,
                46,
                "bold"
            )
        )

        brain.pack(
            pady=(0, 10)
        )

        # Greeting
        greeting = tk.Label(
            center,
            text="What's on the agenda today?",
            fg=self.design.TEXT,
            bg=self.design.BACKGROUND,
            font=(
                self.design.FONT,
                25,
                "bold"
            )
        )

        greeting.pack()

        subtitle = tk.Label(
            center,
            text=(
                "Ask, build, automate, learn — "
                "your StarV AI assistant."
            ),
            fg=self.design.TEXT_SECONDARY,
            bg=self.design.BACKGROUND,
            font=(
                self.design.FONT,
                12
            )
        )

        subtitle.pack(
            pady=(8, 25)
        )

        # Prompt bar
        self._build_prompt_bar(center)

        # Quick actions
        quick = tk.Frame(
            center,
            bg=self.design.BACKGROUND
        )

        quick.pack(
            fill="x",
            pady=18
        )

        for action in self.design.QUICK_ACTIONS:

            button = tk.Button(
                quick,
                text=action,
                command=lambda a=action:
                    self.quick_action(a),
                fg=self.design.TEXT,
                bg=self.design.PANEL,
                activebackground=self.design.PANEL_LIGHT,
                activeforeground=self.design.TEXT,
                borderwidth=1,
                relief="solid",
                padx=13,
                pady=8,
                font=(
                    self.design.FONT,
                    9
                )
            )

            button.pack(
                side="left",
                padx=4
            )

        # Suggestion cards
        cards = tk.Frame(
            center,
            bg=self.design.BACKGROUND
        )

        cards.pack(
            fill="x",
            pady=10
        )

        for card_data in self.design.SUGGESTION_CARDS:

            card = tk.Frame(
                cards,
                bg=self.design.PANEL,
                highlightbackground=self.design.BORDER,
                highlightthickness=1
            )

            card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=5
            )

            card_title = tk.Label(
                card,
                text=card_data["title"],
                fg=self.design.TEXT,
                bg=self.design.PANEL,
                font=(
                    self.design.FONT,
                    11,
                    "bold"
                )
            )

            card_title.pack(
                anchor="w",
                padx=15,
                pady=(15, 5)
            )

            description = tk.Label(
                card,
                text=card_data["description"],
                fg=self.design.TEXT_SECONDARY,
                bg=self.design.PANEL,
                justify="left",
                wraplength=180,
                font=(
                    self.design.FONT,
                    9
                )
            )

            description.pack(
                anchor="w",
                padx=15,
                pady=(0, 15)
            )

        # Footer
        footer = tk.Label(
            welcome_frame,
            text=self.design.FOOTER_TEXT,
            fg=self.design.TEXT_MUTED,
            bg=self.design.BACKGROUND,
            font=(
                self.design.FONT,
                9
            )
        )

        footer.place(
            relx=0.5,
            rely=1.0,
            anchor="s",
            y=-8
        )

    # =========================================================
    # CHAT VIEW
    # =========================================================

    def _show_chat_screen(self):
        """Switch to the scrollable chat view."""

        self._chat_active = True

        # Clear workspace
        for child in self.workspace.winfo_children():
            child.destroy()

        self.workspace.grid_rowconfigure(0, weight=1)
        self.workspace.grid_rowconfigure(1, weight=0)
        self.workspace.grid_columnconfigure(0, weight=1)

        # -------------------------------------------------
        # Scrollable message area
        # -------------------------------------------------

        msg_container = tk.Frame(
            self.workspace,
            bg=self.design.BACKGROUND
        )

        msg_container.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        msg_container.grid_rowconfigure(0, weight=1)
        msg_container.grid_columnconfigure(0, weight=1)

        self._chat_canvas = tk.Canvas(
            msg_container,
            bg=self.design.BACKGROUND,
            highlightthickness=0,
            bd=0
        )

        scrollbar = tk.Scrollbar(
            msg_container,
            orient="vertical",
            command=self._chat_canvas.yview,
            bg=self.design.PANEL,
            troughcolor=self.design.BACKGROUND,
            activebackground=self.design.PANEL_LIGHT,
            relief="flat",
            width=8
        )

        self._chat_canvas.configure(
            yscrollcommand=scrollbar.set
        )

        self._chat_canvas.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        scrollbar.grid(
            row=0,
            column=1,
            sticky="ns"
        )

        # Inner frame that holds all message bubbles
        self._messages_frame = tk.Frame(
            self._chat_canvas,
            bg=self.design.BACKGROUND
        )

        self._canvas_window = self._chat_canvas.create_window(
            (0, 0),
            window=self._messages_frame,
            anchor="nw"
        )

        # Resize inner frame to canvas width
        def _on_canvas_resize(event):
            self._chat_canvas.itemconfig(
                self._canvas_window,
                width=event.width
            )

        self._chat_canvas.bind(
            "<Configure>",
            _on_canvas_resize
        )

        # Update scrollregion when messages are added
        def _on_frame_resize(event):
            self._chat_canvas.configure(
                scrollregion=self._chat_canvas.bbox("all")
            )

        self._messages_frame.bind(
            "<Configure>",
            _on_frame_resize
        )

        # Mouse-wheel scrolling
        def _on_mousewheel(event):
            self._chat_canvas.yview_scroll(
                int(-1 * (event.delta / 120)),
                "units"
            )

        self._chat_canvas.bind_all(
            "<MouseWheel>",
            _on_mousewheel
        )

        # -------------------------------------------------
        # Bottom input bar
        # -------------------------------------------------

        input_container = tk.Frame(
            self.workspace,
            bg=self.design.BACKGROUND,
            pady=10
        )

        input_container.grid(
            row=1,
            column=0,
            sticky="ew"
        )

        input_container.grid_columnconfigure(0, weight=1)

        prompt_wrapper = tk.Frame(
            input_container,
            bg=self.design.BACKGROUND
        )

        prompt_wrapper.pack(
            fill="x",
            padx=60
        )

        self._build_prompt_bar(prompt_wrapper)

        # Footer under input
        footer = tk.Label(
            input_container,
            text=self.design.FOOTER_TEXT,
            fg=self.design.TEXT_MUTED,
            bg=self.design.BACKGROUND,
            font=(self.design.FONT, 9)
        )

        footer.pack(pady=(4, 0))

        # Replay existing history
        for sender, message in self.chat_history:
            self._render_bubble(sender, message)

    # =========================================================
    # PROMPT INPUT BAR  (shared by welcome + chat screens)
    # =========================================================

    def _build_prompt_bar(self, parent):
        """Build the prompt input bar inside *parent*."""

        prompt_frame = tk.Frame(
            parent,
            bg=self.design.PANEL,
            highlightbackground=self.design.BORDER,
            highlightthickness=1
        )

        prompt_frame.pack(
            fill="x"
        )

        attach = tk.Button(
            prompt_frame,
            text="+",
            command=self.attach_file,
            fg=self.design.TEXT,
            bg=self.design.PANEL,
            activebackground=self.design.PANEL_LIGHT,
            activeforeground=self.design.TEXT,
            borderwidth=0,
            font=(
                self.design.FONT,
                20
            )
        )

        attach.pack(
            side="left",
            padx=10
        )

        self.prompt = tk.Entry(
            prompt_frame,
            bg=self.design.PANEL,
            fg=self.design.TEXT,
            insertbackground=self.design.TEXT,
            relief="flat",
            font=(
                self.design.FONT,
                13
            )
        )

        self.prompt.pack(
            side="left",
            fill="x",
            expand=True,
            ipady=14
        )

        self.prompt.bind(
            "<Return>",
            lambda event: self.send_message()
        )

        think = tk.Button(
            prompt_frame,
            text="â—ˆ Think",
            command=self.think_mode,
            fg=self.design.TEXT_SECONDARY,
            bg=self.design.PANEL,
            activebackground=self.design.PANEL_LIGHT,
            activeforeground=self.design.TEXT,
            borderwidth=0
        )

        think.pack(
            side="right",
            padx=8
        )

        mic = tk.Button(
            prompt_frame,
            text="â™©",
            command=self.voice_input,
            fg=self.design.TEXT,
            bg=self.design.PANEL,
            activebackground=self.design.PANEL_LIGHT,
            activeforeground=self.design.TEXT,
            borderwidth=0,
            font=(
                self.design.FONT,
                16
            )
        )

        mic.pack(
            side="right",
            padx=5
        )

        send = tk.Button(
            prompt_frame,
            text="âž¤",
            command=self.send_message,
            fg="white",
            bg=self.design.ACCENT,
            activebackground=self.design.ACCENT_HOVER,
            borderwidth=0,
            width=4,
            font=(
                self.design.FONT,
                12,
                "bold"
            )
        )

        send.pack(
            side="right",
            padx=6,
            pady=6
        )

        self.prompt.focus_set()

    # =========================================================
    # CHAT BUBBLE RENDERING
    # =========================================================

    def _render_bubble(self, sender, message):
        """Append one message bubble to the chat frame."""

        is_user = (sender == "You")

        # Row container â€” aligns bubble left (AI) or right (user)
        row = tk.Frame(
            self._messages_frame,
            bg=self.design.BACKGROUND
        )

        row.pack(
            fill="x",
            padx=20,
            pady=6
        )

        if is_user:

            # â”€â”€ User bubble â”€â”€ right-aligned, accent border
            bubble_bg = self.design.PANEL_LIGHT
            label_fg = self.design.TEXT
            label_font = (self.design.FONT, 11)
            anchor_side = "e"
            sender_label_text = "You"
            sender_label_fg = self.design.ACCENT

        else:

            # â”€â”€ AI bubble â”€â”€ left-aligned, subtle panel
            bubble_bg = self.design.PANEL
            label_fg = self.design.TEXT
            label_font = (self.design.FONT, 11)
            anchor_side = "w"
            sender_label_text = "Personal-AI"
            sender_label_fg = self.design.SUCCESS

        # Bubble outer frame (gives the "card" look)
        bubble_outer = tk.Frame(
            row,
            bg=self.design.BORDER
        )

        bubble_inner = tk.Frame(
            bubble_outer,
            bg=bubble_bg
        )

        # Sender name
        sender_lbl = tk.Label(
            bubble_inner,
            text=sender_label_text,
            fg=sender_label_fg,
            bg=bubble_bg,
            font=(self.design.FONT, 9, "bold"),
            anchor="w"
        )

        sender_lbl.pack(
            anchor="w",
            padx=14,
            pady=(10, 2)
        )

        # Message body
        msg_lbl = tk.Label(
            bubble_inner,
            text=message,
            fg=label_fg,
            bg=bubble_bg,
            font=label_font,
            justify="left",
            anchor="nw",
            wraplength=700
        )

        msg_lbl.pack(
            anchor="w",
            padx=14,
            pady=(0, 12)
        )

        bubble_inner.pack(
            padx=1,
            pady=1
        )

        # Max width for the bubble: 72 % of workspace width
        self.workspace.update_idletasks()
        max_w = max(400, int(self.workspace.winfo_width() * 0.72))
        msg_lbl.configure(wraplength=max_w - 60)

        if is_user:
            bubble_outer.pack(side="right")
        else:
            bubble_outer.pack(side="left")

        # Scroll to bottom after rendering
        self._chat_canvas.update_idletasks()
        self._chat_canvas.yview_moveto(1.0)

    # =========================================================
    # ACTIONS
    # =========================================================

    def send_message(self):

        command = self.prompt.get().strip()

        if not command:
            return

        self.prompt.delete(
            0,
            tk.END
        )

        # Transition to chat view on first message
        if not self._chat_active:
            self.chat_history = []
            self._show_chat_screen()

        self.show_message("You", command)

        try:

            result = self.jarvis.handle_request(
                command,
                recent_history=list(self.chat_history),
                owner_id=self.current_user.get("owner_id"),
            )

            self.show_message(
                "Personal-AI",
                result["message"]
            )

        except Exception as error:

            self.show_message(
                "Personal-AI",
                f"Error: {error}"
            )

    def is_agent_command(self, command):

        command = command.lower().strip()

        prefixes = (
            "open ",
            "type ",
            "press ",
            "create folder ",
            "create file ",
            "write file ",
            "read file ",
            "run python ",
            "create project ",
            "create a ",
            "create website ",
            "build ",
        )

        return command.startswith(prefixes)

    def show_message(
        self,
        sender,
        message
    ):
        """Append a message to the in-window chat history."""

        self.chat_history.append((sender, message))

        if self._chat_active:
            self._render_bubble(sender, message)

    # =========================================================
    # SIDEBAR ACTIONS
    # =========================================================

    def sidebar_action(
        self,
        item
    ):

        if item == "New chat":
            self.new_chat()

        elif item == "Projects":
            self.show_info(
                "Projects",
                "Your generated applications will appear here."
            )

        elif item == "Library":
            self.show_info(
                "Library",
                "Your saved knowledge and files will appear here."
            )

        elif item == "Scheduled":
            self.show_info(
                "Scheduled",
                "Scheduled AI tasks will appear here."
            )

        elif item == "Plugins":
            self.show_info(
                "Plugins",
                "Connected tools and services will appear here."
            )

        elif item == "Codex":
            self.show_info(
                "Codex",
                "Coding workspace."
            )

        elif item == "More":
            self.show_info(
                "More",
                "Additional Personal-AI features."
            )

    # =========================================================
    # TOP TABS
    # =========================================================

    def change_tab(
        self,
        tab
    ):

        self.current_tab = tab

        if tab == "Chat":

            self.chat_button.configure(
                bg=self.design.PANEL_LIGHT,
                fg=self.design.TEXT
            )

            self.work_button.configure(
                bg=self.design.PANEL,
                fg=self.design.TEXT_SECONDARY
            )

        else:

            self.work_button.configure(
                bg=self.design.PANEL_LIGHT,
                fg=self.design.TEXT
            )

            self.chat_button.configure(
                bg=self.design.PANEL,
                fg=self.design.TEXT_SECONDARY
            )

    # =========================================================
    # ACCOUNT
    # =========================================================

    def toggle_account(self):

        if self.account_open:
            return

        self.account_open = True

        popup = tk.Toplevel(self.root)

        popup.title("Personal-AI Account")
        popup.geometry("360x470")

        popup.configure(
            bg=self.design.PANEL
        )

        popup.resizable(
            False,
            False
        )

        user = self.current_user or {}

        name = user.get(
            "name",
            "Personal User"
        )

        email = user.get(
            "email",
            "Not signed in"
        )

        provider = user.get(
            "provider",
            "local"
        )

        initials = "".join(
            part[0]
            for part in name.split()
            if part
        )[:2].upper()

        avatar = tk.Label(
            popup,
            text=initials or "U",
            fg="white",
            bg=self.design.ACCENT,
            font=(
                self.design.FONT,
                16,
                "bold"
            ),
            width=5,
            height=2
        )

        avatar.pack(
            pady=(25, 10)
        )

        tk.Label(
            popup,
            text=name,
            fg=self.design.TEXT,
            bg=self.design.PANEL,
            font=(
                self.design.FONT,
                15,
                "bold"
            )
        ).pack()

        tk.Label(
            popup,
            text=email,
            fg=self.design.TEXT_SECONDARY,
            bg=self.design.PANEL,
            font=(
                self.design.FONT,
                10
            )
        ).pack(
            pady=(4, 3)
        )

        tk.Label(
            popup,
            text=f"Signed in with {provider}",
            fg=self.design.SUCCESS,
            bg=self.design.PANEL,
            font=(
                self.design.FONT,
                9
            )
        ).pack(
            pady=(0, 20)
        )

        tk.Button(
            popup,
            text="Profile",
            command=lambda: self.open_account_page(
                "Profile"
            ),
            fg=self.design.TEXT,
            bg=self.design.PANEL,
            activebackground=self.design.PANEL_LIGHT,
            activeforeground=self.design.TEXT,
            borderwidth=0,
            anchor="w",
            pady=11
        ).pack(
            fill="x",
            padx=25
        )

        tk.Button(
            popup,
            text="Settings",
            command=lambda: self.open_account_page(
                "Settings"
            ),
            fg=self.design.TEXT,
            bg=self.design.PANEL,
            activebackground=self.design.PANEL_LIGHT,
            activeforeground=self.design.TEXT,
            borderwidth=0,
            anchor="w",
            pady=11
        ).pack(
            fill="x",
            padx=25
        )

        tk.Button(
            popup,
            text="Security",
            command=self.open_security_panel,
            fg=self.design.TEXT,
            bg=self.design.PANEL,
            activebackground=self.design.PANEL_LIGHT,
            activeforeground=self.design.TEXT,
            borderwidth=0,
            anchor="w",
            pady=11
        ).pack(
            fill="x",
            padx=25
        )

        tk.Button(
            popup,
            text="Sign out",
            command=lambda: self.sign_out(
                popup
            ),
            fg=self.design.ERROR,
            bg=self.design.PANEL,
            activebackground=self.design.PANEL_LIGHT,
            activeforeground=self.design.ERROR,
            borderwidth=0,
            anchor="w",
            pady=11
        ).pack(
            fill="x",
            padx=25
        )

        popup.protocol(
            "WM_DELETE_WINDOW",
            lambda: self.close_account_popup(
                popup
            )
        )

    def close_account_popup(self, popup):

        self.account_open = False

        popup.destroy()

    def open_account_page(self, page):

        self.show_info(
            page,
            f"{page} page will be opened here."
        )

    def open_security_panel(self):

        if self.account_open:
            self.account_open = False

        try:
            from ui.security_panel import SecurityPanel
            SecurityPanel(self.root, security_manager=self.agent.security_manager)
        except Exception as error:
            self.show_info(
                "Security",
                f"Unable to open Security Panel: {error}"
            )

    def sign_out(self, popup):

        from security.auth_manager import AuthManager

        auth = AuthManager()

        result = auth.sign_out()

        self.close_account_popup(
            popup
        )

        if result["success"]:

            self.root.destroy()

            from ui.auth_gui import AuthenticationGUI

            login = AuthenticationGUI()

            login.run()

        else:

            self.show_info(
                "Sign out",
                result["message"]
            )

    def google_login(self):

        self.show_info(
            "Google Login",
            "Google account authentication will be connected through the official OAuth flow."
        )

    # =========================================================
    # QUICK ACTIONS
    # =========================================================

    def quick_action(
        self,
        action
    ):

        self.prompt.delete(
            0,
            tk.END
        )

        if action == "Create an image or sticker":

            self.prompt.insert(
                0,
                "Create an image or sticker"
            )

        elif action == "Write or edit":

            self.prompt.insert(
                0,
                "Help me write or edit"
            )

        elif action == "Search the web":

            self.prompt.insert(
                0,
                "Search the web for "
            )

        elif action == "Analyze a file":

            self.prompt.insert(
                0,
                "Analyze this file"
            )

        else:

            self.show_info(
                "More",
                "More Personal-AI tools."
            )

    # =========================================================
    # OTHER
    # =========================================================

    def new_chat(self):
        """Clear history and return to the welcome screen."""

        self.chat_history = []

        # Also clear the AI's internal conversation-context window.
        try:
            self.ai.clear_context()
        except Exception:
            pass

        # Unbind mouse-wheel if chat was active
        try:
            self._chat_canvas.unbind_all("<MouseWheel>")
        except Exception:
            pass

        self._show_welcome_screen()

    def search_action(self):

        self.show_info(
            "Search",
            "Personal-AI search."
        )

    def attach_file(self):

        self.show_info(
            "Attach",
            "File attachment support."
        )

    def think_mode(self):

        self.show_info(
            "Think",
            "Extended reasoning mode."
        )

    def voice_input(self):

        self.show_info(
            "Voice",
            "Voice interaction."
        )

    def show_security(self):

        self.show_info(
            "Security",
            "Permissions, build approval and "
            "protected computer actions are enabled."
        )

    def toggle_theme(self):

        self.show_info(
            "Theme",
            "Theme customization will be available "
            "through Personal-AI settings."
        )

    def show_info(
        self,
        title,
        message
    ):

        popup = tk.Toplevel(
            self.root
        )

        popup.title(
            title
        )

        popup.geometry(
            "500x250"
        )

        popup.configure(
            bg=self.design.BACKGROUND
        )

        label = tk.Label(
            popup,
            text=message,
            fg=self.design.TEXT,
            bg=self.design.BACKGROUND,
            wraplength=430,
            justify="left",
            font=(
                self.design.FONT,
                11
            )
        )

        label.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=30
        )

    # =========================================================
    # RUN
    # =========================================================

    def run(self):

        self.root.mainloop()


# =============================================================
# START
# =============================================================

PersonalAIGUI = StarVGUI


if __name__ == "__main__":

    app = StarVGUI()
    app.run()
