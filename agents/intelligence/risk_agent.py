"""
Global risk assessment agent.

Aggregates signals from all other agents to produce a comprehensive
global health risk matrix, scoring countries and regions on a
0-100 scale based on signal density, severity, and trajectory.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

import structlog

from agents.base_agent import BaseAgent
from agents.swarm_memory import swarm_memory
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

SEVERITY_WEIGHTS = {"watch": 1, "warning": 3, "critical": 8}
RISK_THRESHOLDS = {"critical": 60, "high": 35, "medium": 15, "low": 0}


class RiskAgent(BaseAgent):
    """Computes global health risk assessments from aggregated swarm signals."""

    name = "risk_agent"
    category = "intelligence"
    description = "Global health risk matrix computation"

    def _compute_country_risk(self, signals: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Compute risk score for a country's signals.

        Risk score = sum(severity_weight * confidence) normalized to 0-100.
        """
        if not signals:
            return {"score": 0, "level": "low", "signal_count": 0}

        raw_score = sum(
            SEVERITY_WEIGHTS.get(s.get("severity", "watch"), 1) * s.get("confidence", 0.5)
            for s in signals
        )
        # Normalize: cap at 100
        normalized = min(raw_score * 5, 100)

        risk_level = "low"
        for level, threshold in RISK_THRESHOLDS.items():
            if normalized >= threshold:
                risk_level = level
                break

        pathogens = list({s.get("pathogen") for s in signals if s.get("pathogen")})
        agents = list({s.get("agent_name") for s in signals if s.get("agent_name")})

        return {
            "score": round(normalized, 1),
            "level": risk_level,
            "signal_count": len(signals),
            "pathogens": pathogens,
            "detecting_agents": agents,
        }

    async def run(self) -> list[OutbreakSignal]:
        """Compute global risk matrix and store to swarm memory."""
        findings = swarm_memory.read_all_findings(since_minutes=60)

        # Aggregate signals by country
        country_signals: dict[str, list[dict[str, Any]]] = defaultdict(list)
        region_signals: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for finding in findings:
            for sig_data in finding.get("signals", []):
                country = sig_data.get("country", "Unknown")
                region = sig_data.get("region", "Unknown")
                country_signals[country].append(sig_data)
                region_signals[region].append(sig_data)

        # Compute risk per country
        risk_matrix: dict[str, Any] = {}
        for country, signals in country_signals.items():
            risk_matrix[country] = self._compute_country_risk(signals)

        # Sort by risk score
        sorted_risks = sorted(
            risk_matrix.items(),
            key=lambda x: x[1]["score"],
            reverse=True,
        )

        global_risk = {
            "computed_at": datetime.utcnow().isoformat(),
            "total_countries_monitored": len(risk_matrix),
            "highest_risk_countries": [
                {"country": c, **r} for c, r in sorted_risks[:10]
            ],
            "region_summary": {
                region: self._compute_country_risk(sigs)
                for region, sigs in region_signals.items()
            },
            "global_alert_level": sorted_risks[0][1]["level"] if sorted_risks else "low",
        }

        swarm_memory.save_state("global_risk_matrix", global_risk)
        self.log.info(
            "risk_matrix_computed",
            countries=len(risk_matrix),
            top_risk=sorted_risks[0] if sorted_risks else None,
        )

        # Emit high-risk signals as OutbreakSignals
        output_signals = []
        for country, risk_data in sorted_risks[:5]:
            if risk_data["level"] in ("high", "critical"):
                signal = OutbreakSignal(
                    source="Risk Assessment Matrix",
                    agent_name=self.name,
                    pathogen=risk_data["pathogens"][0] if risk_data["pathogens"] else None,
                    region="Unknown",
                    country=country,
                    severity="critical" if risk_data["level"] == "critical" else "warning",
                    confidence=min(risk_data["score"] / 100, 0.95),
                    raw_text=f"High risk score ({risk_data['score']}/100) for {country}. "
                             f"Pathogens: {', '.join(risk_data['pathogens'])}",
                    sources=[],
                    metadata=risk_data,
                )
                output_signals.append(signal)

        return output_signals
