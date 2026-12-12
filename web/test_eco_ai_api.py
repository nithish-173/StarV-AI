import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from web import api_server


class EcoAIAPITests(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(api_server.app)

    def test_snapshot_requires_authentication(self):
        response = self.client.get("/api/eco-ai/snapshot")
        self.assertEqual(response.status_code, 401)

    def test_snapshot_returns_collected_report(self):
        expected = {
            "eco_ai_status": "success",
            "measurement_completeness": {
                "status": "partial",
                "available": ["cpu_and_ram_telemetry"],
                "unavailable": ["whole_device_energy"],
                "limitations": [],
            },
            "recommendation_report": {
                "recommendation_mode": "monitor_and_recommend",
                "system_actions_executed": False,
                "recommendations": [],
            },
        }

        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "collect_eco_snapshot",
            return_value=expected,
        ) as mock_snapshot:
            response = self.client.get("/api/eco-ai/snapshot")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        mock_snapshot.assert_called_once_with()
        self.assertFalse(
            response.json()["recommendation_report"]["system_actions_executed"]
        )

    def test_snapshot_collection_failure_returns_safe_error(self):
        with patch.object(
            api_server,
            "authenticated_user_id",
            return_value=7,
        ), patch.object(
            api_server,
            "collect_eco_snapshot",
            side_effect=RuntimeError("internal diagnostic"),
        ):
            response = self.client.get("/api/eco-ai/snapshot")

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json()["detail"],
            "Eco-AI snapshot could not be collected.",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
