"""Tests for agent base class and swarm memory."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agents.base_agent import BaseAgent
from agents.swarm_memory import SwarmSharedMemory
from core.models import AgentFinding, OutbreakSignal


class ConcreteAgent(BaseAgent):
    """Minimal concrete agent for testing."""

    name = "test_agent"
    category = "ingestion"
    description = "Test agent"

    def __init__(self, signals=None, raise_error=False):
        super().__init__()
        self._signals = signals or []
        self._raise_error = raise_error

    async def run(self) -> list[OutbreakSignal]:
        if self._raise_error:
            raise RuntimeError("Test error")
        return self._signals


class TestBaseAgent:
    @pytest.mark.asyncio
    async def test_execute_returns_finding(self):
        agent = ConcreteAgent()
        finding = await agent.execute()
        assert isinstance(finding, AgentFinding)
        assert finding.agent_name == "test_agent"

    @pytest.mark.asyncio
    async def test_execute_with_signals(self):
        signals = [
            OutbreakSignal(source="test", region="Africa", country="Nigeria", confidence=0.7)
        ]
        agent = ConcreteAgent(signals=signals)
        finding = await agent.execute()
        assert len(finding.signals) == 1
        assert finding.signals[0].country == "Nigeria"

    @pytest.mark.asyncio
    async def test_execute_handles_error_gracefully(self):
        agent = ConcreteAgent(raise_error=True)
        finding = await agent.execute()
        # Should not raise, returns empty finding
        assert isinstance(finding, AgentFinding)
        assert len(finding.signals) == 0
        assert agent._error_count == 1

    @pytest.mark.asyncio
    async def test_run_count_increments(self):
        agent = ConcreteAgent()
        assert agent._run_count == 0
        await agent.execute()
        assert agent._run_count == 1
        await agent.execute()
        assert agent._run_count == 2

    @pytest.mark.asyncio
    async def test_is_running_flag(self):
        agent = ConcreteAgent()
        assert agent._is_running is False
        await agent.execute()
        assert agent._is_running is False  # Should be reset after execute

    def test_stats_property(self):
        agent = ConcreteAgent()
        stats = agent.stats
        assert "name" in stats
        assert "run_count" in stats
        assert "error_count" in stats


class TestSwarmSharedMemory:
    def setup_method(self):
        """Create a fresh SwarmSharedMemory with a tmp directory for each test."""
        self.tmp_dir = tempfile.mkdtemp()
        self.memory = SwarmSharedMemory()
        # Patch the workspace to use a temp directory
        self.memory._ws = Path(self.tmp_dir)
        for subdir in ("findings", "alerts", "consensus", "state"):
            (Path(self.tmp_dir) / subdir).mkdir()

    def test_publish_finding(self):
        path = self.memory.publish_finding("test_agent", {"signals": [], "summary": "test"})
        assert Path(path).exists()

    def test_read_all_findings_empty(self):
        findings = self.memory.read_all_findings(since_minutes=15)
        assert findings == []

    def test_publish_and_read_finding(self):
        self.memory.publish_finding("agent_a", {"signals": [{"country": "Nigeria"}], "summary": "found"})
        findings = self.memory.read_all_findings(since_minutes=60)
        assert len(findings) == 1
        assert findings[0]["agent_name"] == "agent_a"

    def test_record_signal_and_check_consensus(self):
        outbreak_id = "test_outbreak_001"
        self.memory.record_signal(outbreak_id, "who_agent", {"severity": "critical"})
        result = self.memory.check_for_consensus(outbreak_id)
        assert result["agent_count"] == 1
        assert result["has_consensus"] is False  # threshold is 3

    def test_consensus_threshold(self):
        outbreak_id = "test_outbreak_002"
        for agent in ["who_agent", "gdelt_agent", "rss_agent"]:
            self.memory.record_signal(outbreak_id, agent, {"severity": "warning"})
        result = self.memory.check_for_consensus(outbreak_id)
        assert result["agent_count"] == 3
        assert result["has_consensus"] is True

    def test_save_and_load_alert(self):
        alert_data = {"id": "alert_001", "risk_level": "high", "country": "Nigeria", "is_active": True}
        self.memory.save_alert("alert_001", alert_data)
        loaded = self.memory.load_alert("alert_001")
        assert loaded is not None
        assert loaded["risk_level"] == "high"

    def test_load_nonexistent_alert(self):
        result = self.memory.load_alert("nonexistent_id")
        assert result is None

    def test_list_alerts(self):
        self.memory.save_alert("a1", {"id": "a1", "is_active": True, "risk_level": "high"})
        self.memory.save_alert("a2", {"id": "a2", "is_active": False, "risk_level": "low"})
        active = self.memory.list_alerts(active_only=True)
        all_alerts = self.memory.list_alerts(active_only=False)
        assert len(active) == 1
        assert len(all_alerts) == 2

    def test_save_and_load_state(self):
        self.memory.save_state("test_key", {"value": 42})
        loaded = self.memory.load_state("test_key")
        assert loaded == {"value": 42}

    def test_load_nonexistent_state(self):
        result = self.memory.load_state("missing_key")
        assert result is None

    def test_is_hf_mounted_false_for_tmp(self):
        # Tmp directory is not the hf-mount path
        assert self.memory.is_hf_mounted() is False


class TestIntelligenceAgents:
    def test_outbreak_key_consistency(self):
        """Same country+pathogen should always produce same key."""
        from agents.intelligence.verification_agent import _outbreak_key

        sig1 = OutbreakSignal(source="WHO", region="Africa", country="Nigeria",
                              confidence=0.8, pathogen="Ebola")
        sig2 = OutbreakSignal(source="GDELT", region="Africa", country="Nigeria",
                              confidence=0.7, pathogen="Ebola")
        assert _outbreak_key(sig1) == _outbreak_key(sig2)

    def test_outbreak_key_differs_by_pathogen(self):
        from agents.intelligence.verification_agent import _outbreak_key

        sig1 = OutbreakSignal(source="WHO", region="Africa", country="Nigeria",
                              confidence=0.8, pathogen="Ebola")
        sig2 = OutbreakSignal(source="WHO", region="Africa", country="Nigeria",
                              confidence=0.8, pathogen="Cholera")
        assert _outbreak_key(sig1) != _outbreak_key(sig2)
