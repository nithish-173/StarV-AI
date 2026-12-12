import tkinter as tk

from security.auth_manager import AuthManager
from ui.design_system import StarVDesign


class AuthenticationGUI:

    def __init__(self, on_login_success=None):

        self.design = StarVDesign()
        self.auth = AuthManager()

        self.on_login_success = on_login_success

        self.root = tk.Tk()

        self.root.title(
            "StarV — Sign in"
        )

        self.root.geometry(
            "520x650"
        )

        self.root.configure(
            bg=self.design.BACKGROUND
        )

        self.show_login()

    # =========================================================
    # CLEAR
    # =========================================================

    def clear(self):

        for widget in self.root.winfo_children():
            widget.destroy()

    # =========================================================
    # COMMON TITLE
    # =========================================================

    def build_header(
        self,
        title,
        subtitle
    ):

        logo = tk.Label(
            self.root,
            text="◉",
            fg=self.design.ACCENT,
            bg=self.design.BACKGROUND,
            font=(
                self.design.FONT,
                42,
                "bold"
            )
        )

        logo.pack(
            pady=(45, 5)
        )

        app_name = tk.Label(
            self.root,
            text="Personal-AI",
            fg=self.design.TEXT,
            bg=self.design.BACKGROUND,
            font=(
                self.design.FONT,
                24,
                "bold"
            )
        )

        app_name.pack()

        heading = tk.Label(
            self.root,
            text=title,
            fg=self.design.TEXT,
            bg=self.design.BACKGROUND,
            font=(
                self.design.FONT,
                18,
                "bold"
            )
        )

        heading.pack(
            pady=(35, 5)
        )

        description = tk.Label(
            self.root,
            text=subtitle,
            fg=self.design.TEXT_SECONDARY,
            bg=self.design.BACKGROUND,
            font=(
                self.design.FONT,
                10
            )
        )

        description.pack()

    # =========================================================
    # LOGIN
    # =========================================================

    def show_login(self):

        self.clear()

        self.build_header(
            "Welcome back",
            "Sign in to continue to Personal-AI"
        )

        form = tk.Frame(
            self.root,
            bg=self.design.BACKGROUND
        )

        form.pack(
            fill="x",
            padx=65,
            pady=25
        )

        # -----------------------------------------------------
        # Email
        # -----------------------------------------------------

        tk.Label(
            form,
            text="Email",
            fg=self.design.TEXT,
            bg=self.design.BACKGROUND,
            anchor="w",
            font=(
                self.design.FONT,
                10,
                "bold"
            )
        ).pack(
            fill="x"
        )

        self.email_entry = tk.Entry(
            form,
            bg=self.design.PANEL,
            fg=self.design.TEXT,
            insertbackground=self.design.TEXT,
            relief="flat",
            font=(
                self.design.FONT,
                11
            )
        )

        self.email_entry.pack(
            fill="x",
            ipady=11,
            pady=(5, 15)
        )

        # -----------------------------------------------------
        # Password
        # -----------------------------------------------------

        tk.Label(
            form,
            text="Password",
            fg=self.design.TEXT,
            bg=self.design.BACKGROUND,
            anchor="w",
            font=(
                self.design.FONT,
                10,
                "bold"
            )
        ).pack(
            fill="x"
        )

        self.password_entry = tk.Entry(
            form,
            show="•",
            bg=self.design.PANEL,
            fg=self.design.TEXT,
            insertbackground=self.design.TEXT,
            relief="flat",
            font=(
                self.design.FONT,
                11
            )
        )

        self.password_entry.pack(
            fill="x",
            ipady=11,
            pady=(5, 20)
        )

        self.login_status = tk.Label(
            form,
            text="",
            fg=self.design.ERROR,
            bg=self.design.BACKGROUND,
            font=(
                self.design.FONT,
                9
            )
        )

        self.login_status.pack()

        # -----------------------------------------------------
        # Login
        # -----------------------------------------------------

        login_button = tk.Button(
            form,
            text="Sign in",
            command=self.login,
            bg=self.design.ACCENT,
            fg="white",
            activebackground=self.design.ACCENT_HOVER,
            activeforeground="white",
            borderwidth=0,
            pady=12,
            font=(
                self.design.FONT,
                11,
                "bold"
            )
        )

        login_button.pack(
            fill="x",
            pady=5
        )

        # -----------------------------------------------------
        # Google
        # -----------------------------------------------------

        google_button = tk.Button(
            form,
            text="G   Continue with Google",
            command=self.google_login,
            bg=self.design.PANEL,
            fg=self.design.TEXT,
            activebackground=self.design.PANEL_LIGHT,
            activeforeground=self.design.TEXT,
            borderwidth=1,
            relief="solid",
            pady=11,
            font=(
                self.design.FONT,
                10
            )
        )

        google_button.pack(
            fill="x",
            pady=8
        )

        # -----------------------------------------------------
        # Register
        # -----------------------------------------------------

        register = tk.Button(
            self.root,
            text="Don't have an account?  Create account",
            command=self.show_register,
            bg=self.design.BACKGROUND,
            fg=self.design.ACCENT,
            activebackground=self.design.BACKGROUND,
            activeforeground=self.design.ACCENT_HOVER,
            borderwidth=0,
            font=(
                self.design.FONT,
                10
            )
        )

        register.pack(
            pady=15
        )

    # =========================================================
    # LOGIN ACTION
    # =========================================================

    def login(self):

        email = self.email_entry.get()
        password = self.password_entry.get()

        result = self.auth.login(
            email,
            password
        )

        if result["success"]:

            if self.on_login_success:

                self.on_login_success(
                    result["user"]
                )

            else:

                self.root.destroy()

        else:

            self.login_status.configure(
                text=result["message"]
            )

    # =========================================================
    # REGISTER
    # =========================================================

    def show_register(self):

        self.clear()

        self.build_header(
            "Create your account",
            "Set up your Personal-AI account"
        )

        form = tk.Frame(
            self.root,
            bg=self.design.BACKGROUND
        )

        form.pack(
            fill="x",
            padx=65,
            pady=20
        )

        # Name

        tk.Label(
            form,
            text="Name",
            fg=self.design.TEXT,
            bg=self.design.BACKGROUND,
            anchor="w"
        ).pack(
            fill="x"
        )

        self.name_entry = tk.Entry(
            form,
            bg=self.design.PANEL,
            fg=self.design.TEXT,
            insertbackground=self.design.TEXT,
            relief="flat"
        )

        self.name_entry.pack(
            fill="x",
            ipady=11,
            pady=(5, 15)
        )

        # Email

        tk.Label(
            form,
            text="Email",
            fg=self.design.TEXT,
            bg=self.design.BACKGROUND,
            anchor="w"
        ).pack(
            fill="x"
        )

        self.register_email = tk.Entry(
            form,
            bg=self.design.PANEL,
            fg=self.design.TEXT,
            insertbackground=self.design.TEXT,
            relief="flat"
        )

        self.register_email.pack(
            fill="x",
            ipady=11,
            pady=(5, 15)
        )

        # Password

        tk.Label(
            form,
            text="Password",
            fg=self.design.TEXT,
            bg=self.design.BACKGROUND,
            anchor="w"
        ).pack(
            fill="x"
        )

        self.register_password = tk.Entry(
            form,
            show="•",
            bg=self.design.PANEL,
            fg=self.design.TEXT,
            insertbackground=self.design.TEXT,
            relief="flat"
        )

        self.register_password.pack(
            fill="x",
            ipady=11,
            pady=(5, 20)
        )

        self.register_status = tk.Label(
            form,
            text="",
            fg=self.design.ERROR,
            bg=self.design.BACKGROUND
        )

        self.register_status.pack()

        create = tk.Button(
            form,
            text="Create account",
            command=self.register,
            bg=self.design.ACCENT,
            fg="white",
            activebackground=self.design.ACCENT_HOVER,
            borderwidth=0,
            pady=12
        )

        create.pack(
            fill="x"
        )

        back = tk.Button(
            self.root,
            text="← Back to sign in",
            command=self.show_login,
            bg=self.design.BACKGROUND,
            fg=self.design.ACCENT,
            borderwidth=0
        )

        back.pack(
            pady=15
        )

    # =========================================================
    # REGISTER ACTION
    # =========================================================

    def register(self):

        name = self.name_entry.get()
        email = self.register_email.get()
        password = self.register_password.get()

        result = self.auth.register(
            name,
            email,
            password
        )

        if result["success"]:

            self.show_login()

            self.login_status.configure(
                text="Account created. Please sign in.",
                fg=self.design.SUCCESS
            )

        else:

            self.register_status.configure(
                text=result["message"]
            )

    # =========================================================
    # GOOGLE
    # =========================================================

    def google_login(self):

        self.show_message(
            "Google Login",
            (
                "Google authentication will be connected "
                "through the official OAuth flow."
            )
        )

    # =========================================================
    # MESSAGE
    # =========================================================

    def show_message(
        self,
        title,
        message
    ):

        popup = tk.Toplevel(
            self.root
        )

        popup.title(title)

        popup.geometry(
            "450x220"
        )

        popup.configure(
            bg=self.design.BACKGROUND
        )

        tk.Label(
            popup,
            text=message,
            fg=self.design.TEXT,
            bg=self.design.BACKGROUND,
            wraplength=380,
            justify="left",
            font=(
                self.design.FONT,
                11
            )
        ).pack(
            fill="both",
            expand=True,
            padx=25,
            pady=25
        )

    # =========================================================
    # RUN
    # =========================================================

    def run(self):

        self.root.mainloop()


if __name__ == "__main__":

    app = AuthenticationGUI()
    app.run()