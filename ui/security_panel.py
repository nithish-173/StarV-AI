import tkinter as tk
from security.security_manager import SecurityManager


class SecurityPanel:

    def __init__(self, parent, on_close=None, security_manager=None):
        self.parent = parent
        self.on_close = on_close
        self.security = (
            security_manager
            if security_manager is not None
            else SecurityManager()
        )

        self.window = tk.Toplevel(parent)
        self.window.title("Personal-AI Security")
        self.window.geometry("620x560")
        self.window.configure(bg="#080B10")
        self.window.resizable(False, False)

        self.build_ui()

    def build_ui(self):
        title = tk.Label(
            self.window,
            text="Security & Permissions",
            font=("Segoe UI", 22, "bold"),
            bg="#080B10",
            fg="#F5F7FA"
        )
        title.pack(anchor="w", padx=30, pady=(25, 5))

        subtitle = tk.Label(
            self.window,
            text="Control what Personal-AI is allowed to access or execute.",
            font=("Segoe UI", 11),
            bg="#080B10",
            fg="#9AA4B2"
        )
        subtitle.pack(anchor="w", padx=30, pady=(0, 20))

        self.permission_rows = {}

        permissions = [
            ("computer_control", "Computer Control"),
            ("file_access", "File Access"),
            ("code_execution", "Code Execution"),
            ("external_application_access", "External Application Access"),
            ("build_approval_required", "Build Approval Required"),
        ]

        for key, label in permissions:
            self.create_permission_row(key, label)

        close_button = tk.Button(
            self.window,
            text="Close",
            command=self.close,
            bg="#171D26",
            fg="#F5F7FA",
            activebackground="#252C36",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=25,
            pady=10
        )
        close_button.pack(anchor="e", padx=30, pady=25)

    def create_permission_row(self, key, label):
        frame = tk.Frame(
            self.window,
            bg="#11161D",
            highlightbackground="#252C36",
            highlightthickness=1
        )
        frame.pack(fill="x", padx=30, pady=6)

        text_frame = tk.Frame(frame, bg="#11161D")
        text_frame.pack(side="left", fill="x", expand=True, padx=15, pady=12)

        tk.Label(
            text_frame,
            text=label,
            font=("Segoe UI", 12, "bold"),
            bg="#11161D",
            fg="#F5F7FA"
        ).pack(anchor="w")

        tk.Label(
            text_frame,
            text="Enabled" if self.security.is_enabled(key) else "Disabled",
            font=("Segoe UI", 9),
            bg="#11161D",
            fg="#9AA4B2"
        ).pack(anchor="w")

        button = tk.Button(
            frame,
            text="ON" if self.security.is_enabled(key) else "OFF",
            command=lambda k=key: self.toggle(k),
            relief="flat",
            width=7,
            bg="#22C55E" if self.security.is_enabled(key) else "#252C36",
            fg="#FFFFFF"
        )
        button.pack(side="right", padx=15)

        self.permission_rows[key] = {
            "button": button,
            "status": text_frame.winfo_children()[1]
        }

    def toggle(self, key):
        if self.security.is_enabled(key):
            self.security.disable(key)
        else:
            self.security.enable(key)

        enabled = self.security.is_enabled(key)

        row = self.permission_rows[key]

        row["button"].config(
            text="ON" if enabled else "OFF",
            bg="#22C55E" if enabled else "#252C36"
        )

        row["status"].config(
            text="Enabled" if enabled else "Disabled"
        )

    def close(self):
        self.window.destroy()

        if self.on_close:
            self.on_close()