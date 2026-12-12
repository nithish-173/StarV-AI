import hashlib
import hmac
import json
import secrets
import uuid
from pathlib import Path

from web.user_store import upsert_user, get_user


class AuthManager:

    def __init__(self):

        self.security_root = (
            Path(__file__).resolve().parent
        )

        self.account_file = (
            self.security_root / "accounts.json"
        )

        self.session_file = (
            self.security_root / "session.json"
        )

        self.security_root.mkdir(
            parents=True,
            exist_ok=True
        )

    # =========================================================
    # INTERNAL FILE HELPERS
    # =========================================================

    def _load_accounts(self):

        if not self.account_file.exists():
            return {}

        try:

            with open(
                self.account_file,
                "r",
                encoding="utf-8"
            ) as file:

                return json.load(file)

        except (
            json.JSONDecodeError,
            OSError
        ):

            return {}

    def _save_accounts(
        self,
        accounts
    ):

        with open(
            self.account_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                accounts,
                file,
                indent=4
            )

    # =========================================================
    # PASSWORD HASHING
    # =========================================================

    def _hash_password(
        self,
        password,
        salt=None
    ):

        if salt is None:

            salt = secrets.token_bytes(16)

        password_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            200_000
        )

        return (
            salt.hex(),
            password_hash.hex()
        )

    def _verify_password(
        self,
        password,
        salt_hex,
        stored_hash
    ):

        try:

            salt = bytes.fromhex(
                salt_hex
            )

        except ValueError:

            return False

        _, calculated_hash = (
            self._hash_password(
                password,
                salt
            )
        )

        return hmac.compare_digest(
            calculated_hash,
            stored_hash
        )

    # =========================================================
    # VALIDATION
    # =========================================================

    def _validate_email(
        self,
        email
    ):

        email = email.strip().lower()

        if not email:
            return False

        if "@" not in email:
            return False

        if "." not in email.split("@")[-1]:
            return False

        return True

    def _validate_password(
        self,
        password
    ):

        if len(password) < 8:
            return False

        return True

    # =========================================================
    # REGISTER
    # =========================================================

    def register(
        self,
        name,
        email,
        password
    ):

        name = name.strip()
        email = email.strip().lower()

        if not name:

            return {
                "success": False,
                "message": "Name is required."
            }

        if not self._validate_email(email):

            return {
                "success": False,
                "message": "Enter a valid email address."
            }

        if not self._validate_password(password):

            return {
                "success": False,
                "message": (
                    "Password must contain "
                    "at least 8 characters."
                )
            }

        accounts = self._load_accounts()

        if email in accounts:

            return {
                "success": False,
                "message": (
                    "An account with this email "
                    "already exists."
                )
            }

        salt, password_hash = (
            self._hash_password(
                password
            )
        )

        accounts[email] = {

            "name": name,

            "email": email,

            "password": {
                "salt": salt,
                "hash": password_hash
            },

            "provider": "local"
        }

        self._save_accounts(
            accounts
        )

        return {
            "success": True,
            "message": "Account created successfully."
        }

    # =========================================================
    # LOGIN
    # =========================================================

    def login(
        self,
        email,
        password
    ):

        email = email.strip().lower()

        accounts = self._load_accounts()

        account = accounts.get(
            email
        )

        if account is None:

            return {
                "success": False,
                "message": (
                    "Invalid email or password."
                )
            }

        password_data = account.get(
            "password",
            {}
        )

        valid = self._verify_password(
            password,
            password_data.get(
                "salt",
                ""
            ),
            password_data.get(
                "hash",
                ""
            )
        )

        if not valid:

            return {
                "success": False,
                "message": (
                    "Invalid email or password."
                )
            }

        # -----------------------------------------------------
        # Persistent desktop identity
        # -----------------------------------------------------

        desktop_id = account.get("desktop_id")

        if desktop_id is not None:

            if not isinstance(desktop_id, str):
                return {
                    "success": False,
                    "message": "Invalid desktop account identity."
                }

            try:
                parsed_id = uuid.UUID(desktop_id)
                desktop_id = str(parsed_id)
            except (ValueError, AttributeError):
                return {
                    "success": False,
                    "message": "Invalid desktop account identity."
                }

        else:
            desktop_id = str(uuid.uuid4())
            account["desktop_id"] = desktop_id
            accounts[email] = account

            try:
                self._save_accounts(accounts)
            except OSError:
                return {
                    "success": False,
                    "message": "Unable to save account identity. Please try again."
                }

        # -----------------------------------------------------
        # Central user identity
        # -----------------------------------------------------

        try:

            central_user = upsert_user(
                provider="desktop_local",
                subject=desktop_id,
                email=account["email"],
                email_verified=False,
                name=account["name"]
            )

            central_user_id = central_user.get("id")

            if (
                isinstance(central_user_id, bool)
                or not isinstance(central_user_id, int)
                or central_user_id <= 0
            ):
                raise ValueError("Invalid central user identity.")

            user = {
                "id": central_user_id,
                "user_id": central_user_id,
                "owner_id": central_user_id,
                "name": account["name"],
                "email": account["email"],
                "provider": "desktop_local",
                "subject": desktop_id
            }

            self._create_session(user)

        except Exception:
            return {
                "success": False,
                "message": "Unable to establish account identity. Please try again."
            }

        return {
            "success": True,
            "message": "Login successful.",
            "user": user
        }

    # =========================================================
    # SESSION
    # =========================================================

    def _create_session(
        self,
        user
    ):

        session = {
            "authenticated": True,
            "id": user["id"],
            "user_id": user["id"],
            "owner_id": user["id"],
            "name": user["name"],
            "email": user["email"],
            "provider": "desktop_local",
            "subject": user["subject"]
        }

        with open(
            self.session_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                session,
                file,
                indent=4
            )

    def get_session(self):

        if not self.session_file.exists():
            return None

        try:

            with open(
                self.session_file,
                "r",
                encoding="utf-8"
            ) as file:

                session = json.load(file)

            if not isinstance(session, dict):
                return None

            if session.get("authenticated") is not True:
                return None

            user_id = session.get("id")
            subject = session.get("subject")

            if (
                isinstance(user_id, bool)
                or not isinstance(user_id, int)
                or user_id <= 0
            ):
                return None

            if session.get("provider") != "desktop_local":
                return None

            if not isinstance(subject, str):
                return None

            try:
                subject = str(uuid.UUID(subject))
            except (ValueError, AttributeError):
                return None

            central_user = get_user(
                "desktop_local",
                subject
            )

            if not central_user or central_user.get("id") != user_id:
                return None

            session["user_id"] = user_id
            session["owner_id"] = user_id
            session["subject"] = subject

            return session

        except (
            json.JSONDecodeError,
            OSError,
            Exception
        ):

            return None

    # =========================================================
    # SIGN OUT
    # =========================================================

    def sign_out(self):

        if self.session_file.exists():

            try:

                self.session_file.unlink()

            except OSError:

                return {
                    "success": False,
                    "message": (
                        "Unable to clear session."
                    )
                }

        return {
            "success": True,
            "message": "Signed out successfully."
        }


if __name__ == "__main__":

    print(
        "PERSONAL-AI AUTH MANAGER"
    )
    print(
        "-------------------------"
    )

    auth = AuthManager()

    print(
        "Authentication system ready."
    )