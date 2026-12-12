import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from web import api_server


class EcoAIHistoryAPITests(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(api_server.app)

    def test_capture_requires_authentication(self):
        response = self.client.post("/api/eco-ai/history/capture")
        self.assertEqual(response.status_code, 401)

    def test_capture_collects_and_saves_for_authenticated_user(self):
        snapshot = {
            "timestamp_utc": "2026-11-12T12:00:00+00:00",
            "eco_ai_status": "success",
            "water": {
                "direct_cooling_water": {
                    "litres": None,
                    "status": "unknown_cooling_type",
                }
            },
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "collect_eco_snapshot",
            return_value=snapshot,
        ) as collector, patch.object(
            api_server,
            "save_eco_ai_snapshot",
        ) as saver:
            response = self.client.post("/api/eco-ai/history/capture")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), snapshot)
        collector.assert_called_once_with()
        saver.assert_called_once_with(7, snapshot)

    def test_capture_failure_does_not_return_internal_details(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "collect_eco_snapshot",
            side_effect=RuntimeError("private diagnostic"),
        ), patch.object(
            api_server,
            "save_eco_ai_snapshot",
        ) as saver:
            response = self.client.post("/api/eco-ai/history/capture")

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json()["detail"],
            "Eco-AI history capture could not be completed.",
        )
        saver.assert_not_called()

    def test_history_requires_authentication(self):
        response = self.client.get("/api/eco-ai/history")
        self.assertEqual(response.status_code, 401)

    def test_history_returns_only_authenticated_users_records(self):
        records = [
            {
                "id": 12,
                "captured_at": "2026-11-12T12:00:00+00:00",
                "created_at": "2026-11-12T12:00:01+00:00",
                "snapshot": {"eco_ai_status": "success"},
            }
        ]

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "list_eco_ai_snapshots",
            return_value=records,
        ) as history:
            response = self.client.get("/api/eco-ai/history?limit=25")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"records": records})
        history.assert_called_once_with(7, limit=25)

    def test_history_rejects_invalid_limit(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "list_eco_ai_snapshots",
            side_effect=ValueError("invalid limit"),
        ):
            response = self.client.get("/api/eco-ai/history?limit=0")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            "Invalid Eco-AI history limit.",
        )

    def test_history_storage_failure_returns_safe_error(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "list_eco_ai_snapshots",
            side_effect=RuntimeError("private diagnostic"),
        ):
            response = self.client.get("/api/eco-ai/history")

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json()["detail"],
            "Eco-AI history could not be retrieved.",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
