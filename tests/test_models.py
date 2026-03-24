"""Tests for Pydantic data models."""

from __future__ import annotations

from datetime import datetime

import pytest

from core.models import (
    AgentFinding,
    AlertVerificationRequest,
    ImageAnalysisRequest,
    OutbreakSignal,
    PredictionResult,
    VerifiedAlert,
)


class TestOutbreakSignal:
    def test_create_minimal(self):
        signal = OutbreakSignal(
            source="WHO",
            region="West Africa",
            country="Nigeria",
            confidence=0.75,
        )
        assert signal.severity == "watch"
        assert signal.id is not None
        assert signal.confidence == 0.75

    def test_confidence_clamped(self):
        signal = OutbreakSignal(
            source="test",
            region="r",
            country="c",
            confidence=1.5,  # Should be clamped to 1.0
        )
        assert signal.confidence == 1.0

    def test_confidence_clamped_low(self):
        signal = OutbreakSignal(
            source="test",
            region="r",
            country="c",
            confidence=-0.1,
        )
        assert signal.confidence == 0.0

    def test_severity_values(self):
        for sev in ("watch", "warning", "critical"):
            signal = OutbreakSignal(
                source="test",
                region="r",
                country="c",
                confidence=0.5,
                severity=sev,
            )
            assert signal.severity == sev

    def test_invalid_severity_raises(self):
        with pytest.raises(Exception):
            OutbreakSignal(
                source="test",
                region="r",
                country="c",
                confidence=0.5,
                severity="ultra-critical",  # invalid
            )

    def test_optional_fields(self):
        signal = OutbreakSignal(
            source="test",
            region="r",
            country="Nigeria",
            confidence=0.6,
            lat=9.082,
            lon=8.675,
            pathogen="Ebola",
        )
        assert signal.lat == 9.082
        assert signal.pathogen == "Ebola"

    def test_sources_list(self):
        signal = OutbreakSignal(
            source="WHO",
            region="Africa",
            country="DRC",
            confidence=0.8,
            sources=["https://who.int/1", "https://who.int/2"],
        )
        assert len(signal.sources) == 2


class TestVerifiedAlert:
    def test_create_minimal(self):
        alert = VerifiedAlert(
            signals=[],
            consensus_score=0.85,
            confirmed_by=["who_agent", "gdelt_agent", "rss_agent"],
            region="Africa",
            country="DRC",
        )
        assert alert.risk_level == "low"
        assert alert.is_active is True

    def test_risk_levels(self):
        for level in ("low", "medium", "high", "critical"):
            alert = VerifiedAlert(
                consensus_score=0.9,
                confirmed_by=["a"],
                region="r",
                country="c",
                risk_level=level,
            )
            assert alert.risk_level == level

    def test_recommendations_default_empty(self):
        alert = VerifiedAlert(
            consensus_score=0.7,
            confirmed_by=["a"],
            region="r",
            country="c",
        )
        assert alert.recommendations == []

    def test_with_signals(self):
        signals = [
            OutbreakSignal(source="WHO", region="Africa", country="DRC", confidence=0.8),
            OutbreakSignal(source="GDELT", region="Africa", country="DRC", confidence=0.7),
        ]
        alert = VerifiedAlert(
            signals=signals,
            consensus_score=0.75,
            confirmed_by=["who_agent", "gdelt_agent", "cdc_agent"],
            region="Africa",
            country="DRC",
        )
        assert len(alert.signals) == 2


class TestAgentFinding:
    def test_create(self):
        finding = AgentFinding(
            agent_name="who_agent",
            category="ingestion",
        )
        assert finding.agent_name == "who_agent"
        assert finding.signals == []

    def test_with_signals(self):
        signal = OutbreakSignal(source="WHO", region="r", country="c", confidence=0.5)
        finding = AgentFinding(
            agent_name="who_agent",
            category="ingestion",
            signals=[signal],
            summary="1 signal found",
        )
        assert len(finding.signals) == 1
        assert finding.summary == "1 signal found"


class TestAlertVerificationRequest:
    def test_valid_actions(self):
        for action in ("confirm", "dispute", "escalate", "resolve"):
            req = AlertVerificationRequest(alert_id="test_id", action=action)
            assert req.action == action

    def test_invalid_action_raises(self):
        with pytest.raises(Exception):
            AlertVerificationRequest(alert_id="test_id", action="delete")


class TestPredictionResult:
    def test_create(self):
        pred = PredictionResult(
            alert_id="alert_123",
            trajectory="growing",
            r_number=1.8,
            confidence=0.7,
            model_used="heuristic",
        )
        assert pred.trajectory == "growing"
        assert pred.r_number == 1.8

    def test_trajectory_values(self):
        for traj in ("declining", "stable", "growing", "exponential"):
            pred = PredictionResult(
                alert_id="a",
                trajectory=traj,
                confidence=0.5,
                model_used="test",
            )
            assert pred.trajectory == traj
