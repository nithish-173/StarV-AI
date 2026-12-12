from security.auth_manager import AuthManager
from ui.auth_gui import AuthenticationGUI
from ui.personal_ai_gui import StarVGUI


class StarVLauncher:

    def __init__(self):

        self.auth = AuthManager()

    def start(self):

        session = self.auth.get_session()

        if session:

            self.open_main_app(session)

        else:

            self.open_login()

    def open_login(self):

        self.login_app = AuthenticationGUI(
            on_login_success=self.login_success
        )

        self.login_app.run()

    def login_success(self, user):

        self.login_app.root.destroy()

        self.open_main_app(user)

    def open_main_app(self, user):

        self.main_app = StarVGUI(
            current_user=user
        )

        self.main_app.run()


PersonalAILauncher = StarVLauncher


if __name__ == "__main__":

    launcher = StarVLauncher()

    launcher.start()
