import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from fastapi import HTTPException
from starlette.responses import RedirectResponse

from web import api_server, auth_routes


class FakeOAuthClient:
    def __init__(self, userinfo=None):
        self.authorize_access_token = AsyncMock(
            return_value={"userinfo": userinfo} if userinfo is not None else {}
        )
        self.parse_id_token = AsyncMock(return_value=None)
        self.authorize_redirect = AsyncMock(
            return_value=RedirectResponse("https://provider.example/authorize")
        )


class AuthenticationRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api_server.app)

    def make_user(self, **overrides):
        user = {
            "id": "test-user-001",
            "provider": "google",
            "provider_subject": "google-subject-001",
            "email": "test@example.com",
            "email_verified": True,
            "name": "Test User",
            "username": "testuser",
            "date_of_birth": None,
        }
        user.update(overrides)
        return user

    def establish_session(self, provider="google"):
        userinfo = {
            "sub": f"{provider}-subject-001",
            "email": "test@example.com",
            "email_verified": True,
            "name": "Test User",
        }
        fake_client = FakeOAuthClient(userinfo)

        with patch.object(auth_routes, "get_provider", return_value=fake_client), \
             patch.object(auth_routes, "upsert_user", return_value=self.make_user(provider=provider)):
            response = self.client.get(
                f"/api/auth/{provider}/callback",
                follow_redirects=False,
            )

        self.assertEqual(response.status_code, 303)
        return response

    def test_auth_status_reports_provider_configuration(self):
        with patch.object(
            auth_routes,
            "provider_configured",
            side_effect=lambda provider: provider == "google",
        ):
            response = self.client.get("/api/auth/status")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["google_configured"])
        self.assertFalse(data["apple_configured"])
        self.assertTrue(data["login_ready"])

    def test_me_returns_unauthenticated_without_session(self):
        response = self.client.get("/api/auth/me")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"authenticated": False, "user": None},
        )

    def test_unknown_login_provider_returns_404(self):
        response = self.client.get("/api/auth/microsoft/login")

        self.assertEqual(response.status_code, 404)

    def test_login_returns_503_when_provider_is_not_configured(self):
        with patch.object(
            auth_routes,
            "get_provider",
            side_effect=HTTPException(status_code=503, detail="Provider is not configured"),
        ):
            response = self.client.get("/api/auth/google/login")

        self.assertEqual(response.status_code, 503)

    def test_google_login_uses_authorize_redirect(self):
        fake_client = FakeOAuthClient()

        with patch.object(auth_routes, "get_provider", return_value=fake_client):
            response = self.client.get(
                "/api/auth/google/login",
                follow_redirects=False,
            )

        self.assertEqual(response.status_code, 307)
        fake_client.authorize_redirect.assert_awaited_once()
        self.assertIn("https://provider.example/authorize", response.headers["location"])

    def test_apple_login_uses_form_post_response_mode(self):
        fake_client = FakeOAuthClient()

        with patch.object(auth_routes, "get_provider", return_value=fake_client):
            response = self.client.get(
                "/api/auth/apple/login",
                follow_redirects=False,
            )

        self.assertEqual(response.status_code, 307)
        kwargs = fake_client.authorize_redirect.await_args.kwargs
        self.assertEqual(kwargs.get("response_mode"), "form_post")

    def test_google_callback_creates_session_and_user(self):
        userinfo = {
            "sub": "google-subject-001",
            "email": "test@example.com",
            "email_verified": True,
            "name": "Test User",
        }
        fake_client = FakeOAuthClient(userinfo)

        with patch.object(auth_routes, "get_provider", return_value=fake_client), \
             patch.object(auth_routes, "upsert_user", return_value=self.make_user()) as upsert:
            response = self.client.get(
                "/api/auth/google/callback",
                follow_redirects=False,
            )

        self.assertEqual(response.status_code, 303)
        upsert.assert_called_once()
        self.assertEqual(upsert.call_args.kwargs["provider"], "google")
        self.assertEqual(upsert.call_args.kwargs["subject"], "google-subject-001")

        me_response = self.client.get("/api/auth/me")
        self.assertTrue(me_response.json()["authenticated"])
        self.assertEqual(me_response.json()["user"]["id"], "test-user-001")

    def test_apple_post_callback_creates_session(self):
        userinfo = {
            "sub": "apple-subject-001",
            "email": "apple@example.com",
            "email_verified": True,
            "name": "Apple User",
        }
        fake_client = FakeOAuthClient(userinfo)

        with patch.object(auth_routes, "get_provider", return_value=fake_client), \
             patch.object(
                 auth_routes,
                 "upsert_user",
                 return_value=self.make_user(
                     provider="apple",
                     provider_subject="apple-subject-001",
                     email="apple@example.com",
                     name="Apple User",
                 ),
             ):
            response = self.client.post(
                "/api/auth/apple/callback",
                follow_redirects=False,
            )

        self.assertEqual(response.status_code, 303)
        self.assertTrue(self.client.get("/api/auth/me").json()["authenticated"])

    def test_callback_rejects_missing_identity(self):
        fake_client = FakeOAuthClient(userinfo=None)

        with patch.object(auth_routes, "get_provider", return_value=fake_client), \
             patch.object(auth_routes, "upsert_user") as upsert:
            response = self.client.get(
                "/api/auth/google/callback",
                follow_redirects=False,
            )

        self.assertEqual(response.status_code, 401)
        upsert.assert_not_called()

    def test_logout_clears_session(self):
        self.establish_session()

        before = self.client.get("/api/auth/me")
        self.assertTrue(before.json()["authenticated"])

        response = self.client.post("/api/auth/logout")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        after = self.client.get("/api/auth/me")
        self.assertFalse(after.json()["authenticated"])

    def test_profile_requires_authentication(self):
        response = self.client.post(
            "/api/auth/profile",
            json={"name": "Test User", "username": "testuser"},
        )

        self.assertEqual(response.status_code, 401)

    def test_profile_updates_and_normalizes_values(self):
        self.establish_session()
        updated_user = self.make_user(
            name="Updated Name",
            username="newuser",
            date_of_birth="2002-05-10",
        )

        with patch.object(
            auth_routes,
            "update_profile",
            return_value=updated_user,
        ) as update:
            response = self.client.post(
                "/api/auth/profile",
                json={
                    "name": "  Updated Name  ",
                    "username": "  @newuser  ",
                    "date_of_birth": "2002-05-10",
                },
            )

        self.assertEqual(response.status_code, 200)
        update.assert_called_once_with(
            provider="google",
            subject="google-subject-001",
            name="Updated Name",
            username="newuser",
            date_of_birth="2002-05-10",
        )
        self.assertEqual(response.json()["user"]["username"], "newuser")

    def test_profile_rejects_invalid_username(self):
        self.establish_session()

        with patch.object(auth_routes, "update_profile") as update:
            response = self.client.post(
                "/api/auth/profile",
                json={"name": "Test User", "username": "bad username"},
            )

        self.assertEqual(response.status_code, 422)
        update.assert_not_called()

    def test_profile_rejects_invalid_date(self):
        self.establish_session()

        with patch.object(auth_routes, "update_profile") as update:
            response = self.client.post(
                "/api/auth/profile",
                json={
                    "name": "Test User",
                    "username": "testuser",
                    "date_of_birth": "not-a-date",
                },
            )

        self.assertEqual(response.status_code, 422)
        update.assert_not_called()

    def test_profile_returns_404_when_user_record_is_missing(self):
        self.establish_session()

        with patch.object(auth_routes, "update_profile", return_value=None):
            response = self.client.post(
                "/api/auth/profile",
                json={"name": "Test User", "username": "testuser"},
            )

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
