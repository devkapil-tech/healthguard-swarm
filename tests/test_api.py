"""Tests for FastAPI endpoints."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """Create a test client with mocked orchestrator and swarm memory."""
    # We need to patch the lifespan so tests don't start actual loops
    with patch("agents.orchestrator.orchestrator") as mock_orch:
        mock_orch.start = MagicMock()
        mock_orch.stop = MagicMock()
        mock_orch.status = MagicMock(
            running=True,
            active_agents=["who_agent", "gdelt_agent"],
            total_signals_today=42,
            total_alerts_today=3,
            last_ingestion_run=None,
            last_analysis_run=None,
            last_verification_run=None,
            hf_mount_status={"models": False, "data": False, "workspace": False},
            uptime_seconds=300.0,
        )
        from api.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


class TestHealthEndpoints:
    def test_root_returns_html(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "HealthGuard" in resp.text

    def test_health_check(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "timestamp" in data

    def test_mount_status(self, client):
        resp = client.get("/status/mounts")
        assert resp.status_code == 200
        data = resp.json()
        assert "models_mount" in data
        assert "workspace_is_hf_mount" in data


class TestAlertEndpoints:
    def setup_method(self):
        """Set up temp swarm memory for each test."""
        self.tmp_dir = tempfile.mkdtemp()

    @patch("api.routes.alerts.swarm_memory")
    def test_list_alerts_empty(self, mock_memory, client):
        mock_memory.list_alerts.return_value = []
        resp = client.get("/alerts/")
        assert resp.status_code == 200
        assert resp.json() == []

    @patch("api.routes.alerts.swarm_memory")
    def test_list_alerts_with_data(self, mock_memory, client):
        from datetime import datetime
        mock_memory.list_alerts.return_value = [
            {
                "id": "alert_001",
                "signals": [],
                "consensus_score": 0.85,
                "confirmed_by": ["who_agent", "gdelt_agent", "rss_agent"],
                "risk_level": "high",
                "recommendations": [],
                "timestamp": datetime.utcnow().isoformat(),
                "last_updated": datetime.utcnow().isoformat(),
                "is_active": True,
                "region": "Africa",
                "country": "Nigeria",
            }
        ]
        resp = client.get("/alerts/")
        assert resp.status_code == 200
        alerts = resp.json()
        assert len(alerts) == 1
        assert alerts[0]["country"] == "Nigeria"

    @patch("api.routes.alerts.swarm_memory")
    def test_get_alert_not_found(self, mock_memory, client):
        mock_memory.load_alert.return_value = None
        resp = client.get("/alerts/nonexistent_id")
        assert resp.status_code == 404

    @patch("api.routes.alerts.swarm_memory")
    def test_verify_alert_confirm(self, mock_memory, client):
        from datetime import datetime
        mock_memory.load_alert.return_value = {
            "id": "alert_001",
            "signals": [],
            "consensus_score": 0.8,
            "confirmed_by": ["a", "b", "c"],
            "risk_level": "high",
            "recommendations": [],
            "timestamp": datetime.utcnow().isoformat(),
            "last_updated": datetime.utcnow().isoformat(),
            "is_active": True,
            "region": "Africa",
            "country": "Nigeria",
        }
        resp = client.post("/alerts/verify", json={
            "alert_id": "alert_001",
            "action": "confirm",
            "notes": "Verified by field team",
            "verified_by": "Dr. Smith",
        })
        assert resp.status_code == 200
        assert resp.json()["action"] == "confirm"


class TestOutbreakEndpoints:
    @patch("api.routes.outbreaks.swarm_memory")
    def test_list_outbreaks_empty(self, mock_memory, client):
        mock_memory.list_alerts.return_value = []
        mock_memory.load_state.return_value = None
        resp = client.get("/outbreaks/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0

    @patch("api.routes.outbreaks.swarm_memory")
    def test_get_outbreak_not_found(self, mock_memory, client):
        mock_memory.load_alert.return_value = None
        resp = client.get("/outbreaks/nonexistent")
        assert resp.status_code == 404


class TestPredictionEndpoints:
    @patch("api.routes.predictions.swarm_memory")
    def test_list_predictions_empty(self, mock_memory, client):
        mock_memory.list_alerts.return_value = []
        resp = client.get("/predictions/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0

    @patch("api.routes.predictions.swarm_memory")
    def test_get_prediction_no_prediction(self, mock_memory, client):
        from datetime import datetime
        mock_memory.load_alert.return_value = {
            "id": "alert_001",
            "signals": [],
            "consensus_score": 0.8,
            "confirmed_by": ["a", "b", "c"],
            "risk_level": "medium",
            "recommendations": [],
            "timestamp": datetime.utcnow().isoformat(),
            "last_updated": datetime.utcnow().isoformat(),
            "is_active": True,
            "region": "Africa",
            "country": "Nigeria",
            # No "prediction" key
        }
        resp = client.get("/predictions/alert_001")
        assert resp.status_code == 404
