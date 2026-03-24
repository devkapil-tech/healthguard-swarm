"""
Multi-source consensus verification agent.

Reads all agent findings from swarm memory, groups overlapping signals
by geography and pathogen, computes consensus scores, and produces
VerifiedAlert records when consensus_threshold is reached.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import datetime
from typing import Any

import structlog

from agents.base_agent import BaseAgent
from agents.swarm_memory import swarm_memory
from core.alerts import compute_risk_level, generate_recommendations
from core.config import settings
from core.models import OutbreakSignal, VerifiedAlert

logger = structlog.get_logger(__name__)


def _outbreak_key(signal: OutbreakSignal) -> str:
    """Generate a grouping key for signals about the same outbreak."""
    country_norm = signal.country.lower().replace(" ", "_")
    pathogen_norm = (signal.pathogen or "unknown").lower().replace(" ", "_")
    # Hash the key to ensure valid filenames
    raw = f"{country_norm}_{pathogen_norm}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


class VerificationAgent(BaseAgent):
    """Groups outbreak signals and produces consensus-verified alerts."""

    name = "verification_agent"
    category = "intelligence"
    description = "Multi-source consensus outbreak verification"

    async def run(self) -> list[OutbreakSignal]:
        """
        Process recent findings from swarm memory and produce VerifiedAlerts.

        Returns an empty list of OutbreakSignals — verified alerts are written
        directly to swarm memory instead of the signal pipeline.
        """
        findings = swarm_memory.read_all_findings(since_minutes=settings.analysis_interval // 60 + 5)
        self.log.info("verification_findings_read", count=len(findings))

        if not findings:
            return []

        # Collect all signals from all findings
        all_signals: list[OutbreakSignal] = []
        for finding in findings:
            for sig_data in finding.get("signals", []):
                try:
                    signal = OutbreakSignal.model_validate(sig_data)
                    all_signals.append(signal)
                except Exception as exc:
                    self.log.debug("signal_parse_error", error=str(exc))

        self.log.info("verification_total_signals", count=len(all_signals))

        # Group signals by outbreak key
        groups: dict[str, list[OutbreakSignal]] = defaultdict(list)
        for signal in all_signals:
            key = _outbreak_key(signal)
            groups[key].append(signal)

        # Verify groups that meet consensus threshold
        for outbreak_id, signals in groups.items():
            agent_names = list({s.agent_name for s in signals if s.agent_name})
            if len(agent_names) < settings.consensus_threshold:
                continue

            # Compute consensus score
            avg_confidence = sum(s.confidence for s in signals) / len(signals)
            source_diversity = len({s.source for s in signals})
            agent_diversity = len(agent_names)
            consensus_score = min(
                avg_confidence * 0.5 + min(agent_diversity / 10, 1.0) * 0.3 + min(source_diversity / 5, 1.0) * 0.2,
                0.99,
            )

            # Aggregate signal attributes
            country = max(set(s.country for s in signals), key=lambda c: sum(1 for s in signals if s.country == c))
            region = max(set(s.region for s in signals), key=lambda r: sum(1 for s in signals if s.region == r))
            pathogen_candidates = [s.pathogen for s in signals if s.pathogen]
            pathogen = pathogen_candidates[0] if pathogen_candidates else None

            lat_values = [s.lat for s in signals if s.lat is not None]
            lon_values = [s.lon for s in signals if s.lon is not None]
            lat = sum(lat_values) / len(lat_values) if lat_values else None
            lon = sum(lon_values) / len(lon_values) if lon_values else None

            risk_level = compute_risk_level(signals, consensus_score)

            alert = VerifiedAlert(
                id=f"alert_{outbreak_id}",
                signals=signals,
                consensus_score=consensus_score,
                confirmed_by=agent_names,
                risk_level=risk_level,
                pathogen=pathogen,
                region=region,
                country=country,
                lat=lat,
                lon=lon,
            )
            alert.recommendations = generate_recommendations(alert)

            # Persist to swarm memory
            swarm_memory.save_alert(alert.id, alert.model_dump())
            swarm_memory.record_signal(outbreak_id, self.name, {"alert_id": alert.id})
            self.log.info(
                "alert_verified",
                alert_id=alert.id,
                risk_level=risk_level,
                agents=len(agent_names),
                consensus=round(consensus_score, 3),
            )

        return []
