"""
Outbreak trajectory prediction agent.

Uses DeepSeek-R1 reasoning (lazy-loaded via hf-mount) to forecast
outbreak trajectories, R-number estimates, and geographic spread.
Falls back to rule-based heuristics when model unavailable.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Optional

import structlog

from agents.base_agent import BaseAgent
from agents.swarm_memory import swarm_memory
from core.models import OutbreakSignal, PredictionResult, VerifiedAlert

logger = structlog.get_logger(__name__)

R_NUMBER_BY_PATHOGEN = {
    "ebola": 1.8,
    "cholera": 3.0,
    "measles": 15.0,
    "influenza": 1.4,
    "covid": 2.5,
    "dengue": 3.5,
    "mpox": 1.3,
    "plague": 1.3,
    "meningitis": 2.0,
}


class PredictionAgent(BaseAgent):
    """Forecasts outbreak trajectories using ML reasoning and epidemiological models."""

    name = "prediction_agent"
    category = "intelligence"
    description = "Outbreak trajectory prediction with DeepSeek-R1 reasoning"

    def __init__(self) -> None:
        super().__init__()
        self._reasoner: Optional[Any] = None

    async def _get_reasoner(self) -> Optional[Any]:
        """Lazy-load DeepSeek reasoner."""
        if self._reasoner is None:
            try:
                from ml.reasoning import DeepSeekReasoner
                self._reasoner = DeepSeekReasoner()
                await self._reasoner.initialize()
            except Exception as exc:
                self.log.warning("reasoner_unavailable", error=str(exc))
                self._reasoner = None
        return self._reasoner

    def _heuristic_prediction(self, alert: VerifiedAlert) -> PredictionResult:
        """
        Rule-based trajectory prediction when ML model is unavailable.

        Uses known R-numbers per pathogen and signal severity to estimate trajectory.
        """
        pathogen = (alert.pathogen or "unknown").lower()
        r_number = R_NUMBER_BY_PATHOGEN.get(pathogen, 1.5)

        # Adjust R based on signal severity and agent count
        agent_count = len(alert.confirmed_by)
        signal_severity = alert.risk_level
        if signal_severity == "critical":
            r_number *= 1.3
        elif signal_severity == "high":
            r_number *= 1.1

        # Estimate trajectory
        if r_number > 2.5:
            trajectory = "exponential"
        elif r_number > 1.5:
            trajectory = "growing"
        elif r_number > 1.0:
            trajectory = "stable"
        else:
            trajectory = "declining"

        # Rough peak estimate (doubling time heuristic)
        if r_number > 1.0:
            doubling_days = int(7 / (r_number - 1)) if r_number > 1 else 999
            peak_estimate = min(doubling_days * 3, 90)
        else:
            peak_estimate = None

        # Geographic spread forecast
        affected_countries = [alert.country] if alert.country != "Unknown" else []
        if trajectory in ("exponential", "growing") and r_number > 2.0:
            # Add neighboring region countries
            region_neighbors = {
                "West Africa": ["Nigeria", "Ghana", "Senegal", "Cameroon"],
                "East Africa": ["Kenya", "Tanzania", "Uganda", "Ethiopia"],
                "South Asia": ["India", "Pakistan", "Bangladesh", "Nepal"],
                "Southeast Asia": ["Indonesia", "Thailand", "Vietnam", "Philippines"],
            }
            for region, neighbors in region_neighbors.items():
                if region.lower() in alert.region.lower():
                    affected_countries.extend([c for c in neighbors if c not in affected_countries])

        return PredictionResult(
            alert_id=alert.id,
            trajectory=trajectory,
            r_number=round(r_number, 2),
            peak_estimate_days=peak_estimate,
            affected_countries_forecast=affected_countries[:10],
            confidence=0.55,
            model_used="heuristic_epidemiological",
        )

    async def _ml_prediction(self, alert: VerifiedAlert, reasoner: Any) -> Optional[PredictionResult]:
        """Generate ML-powered trajectory prediction."""
        try:
            prompt = (
                f"Analyze this outbreak and predict trajectory:\n"
                f"Pathogen: {alert.pathogen or 'Unknown'}\n"
                f"Region: {alert.region}, {alert.country}\n"
                f"Risk Level: {alert.risk_level}\n"
                f"Confirmed by {len(alert.confirmed_by)} monitoring agents\n"
                f"Consensus score: {alert.consensus_score:.2f}\n\n"
                "Provide: trajectory (declining/stable/growing/exponential), "
                "estimated R-number, peak estimate in days, affected countries forecast."
            )
            result = await asyncio.get_event_loop().run_in_executor(
                None, reasoner.reason, prompt
            )
            return self._parse_ml_result(alert.id, result)
        except Exception as exc:
            self.log.warning("ml_prediction_failed", error=str(exc))
            return None

    def _parse_ml_result(self, alert_id: str, text: str) -> PredictionResult:
        """Parse DeepSeek output into a PredictionResult."""
        import re
        trajectory = "stable"
        for t in ("exponential", "growing", "declining", "stable"):
            if t in text.lower():
                trajectory = t
                break

        r_match = re.search(r"R[_\s]?number[:\s]+([0-9.]+)", text, re.IGNORECASE)
        r_number = float(r_match.group(1)) if r_match else 1.5

        return PredictionResult(
            alert_id=alert_id,
            trajectory=trajectory,
            r_number=r_number,
            confidence=0.72,
            model_used="deepseek-r1-distill",
        )

    async def run(self) -> list[OutbreakSignal]:
        """Generate trajectory predictions for all active alerts."""
        active_alerts = swarm_memory.list_alerts(active_only=True)
        self.log.info("prediction_alerts_found", count=len(active_alerts))

        reasoner = await self._get_reasoner()

        predictions = []
        for alert_data in active_alerts:
            try:
                alert = VerifiedAlert.model_validate(alert_data)
                if reasoner:
                    prediction = await self._ml_prediction(alert, reasoner)
                    if prediction is None:
                        prediction = self._heuristic_prediction(alert)
                else:
                    prediction = self._heuristic_prediction(alert)

                # Store prediction alongside alert
                alert_data["prediction"] = prediction.model_dump()
                swarm_memory.save_alert(alert.id, alert_data)
                predictions.append(prediction)

                self.log.info(
                    "prediction_generated",
                    alert_id=alert.id,
                    trajectory=prediction.trajectory,
                    r_number=prediction.r_number,
                )
            except Exception as exc:
                self.log.warning("prediction_error", error=str(exc))

        return []
