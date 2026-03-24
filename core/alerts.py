"""Alert severity determination and routing logic."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Optional

import httpx
import structlog

from core.config import settings
from core.models import OutbreakSignal, VerifiedAlert

logger = structlog.get_logger(__name__)


def compute_severity(confidence: float, agent_count: int, source_diversity: int) -> str:
    """
    Compute overall severity level from signal attributes.

    Args:
        confidence: Aggregate confidence score (0-1).
        agent_count: Number of agents that reported this signal.
        source_diversity: Number of distinct data sources.

    Returns:
        Severity string: "watch", "warning", or "critical".
    """
    score = (confidence * 0.5) + (min(agent_count, 10) / 10 * 0.3) + (min(source_diversity, 5) / 5 * 0.2)
    if score >= 0.75:
        return "critical"
    if score >= 0.45:
        return "warning"
    return "watch"


def compute_risk_level(signals: list[OutbreakSignal], consensus_score: float) -> str:
    """Map aggregated signals to a risk level for a VerifiedAlert."""
    critical_count = sum(1 for s in signals if s.severity == "critical")
    warning_count = sum(1 for s in signals if s.severity == "warning")

    if critical_count >= 2 or (consensus_score >= 0.85 and critical_count >= 1):
        return "critical"
    if critical_count >= 1 or warning_count >= 3 or consensus_score >= 0.7:
        return "high"
    if warning_count >= 1 or consensus_score >= 0.5:
        return "medium"
    return "low"


def generate_recommendations(alert: VerifiedAlert) -> list[str]:
    """Generate actionable recommendations based on alert attributes."""
    recs: list[str] = []

    if alert.risk_level in ("high", "critical"):
        recs.append("Activate Emergency Operations Center (EOC) protocols immediately.")
        recs.append("Notify WHO IHR focal point and relevant national health authorities.")
        recs.append("Deploy rapid response team to affected region.")

    if alert.risk_level == "critical":
        recs.append("Consider travel advisories for affected region.")
        recs.append("Coordinate with GOARN for international surge capacity.")

    if alert.pathogen:
        recs.append(f"Initiate genomic sequencing of {alert.pathogen} samples for strain identification.")
        recs.append(f"Review stockpiles of relevant countermeasures for {alert.pathogen}.")

    if alert.affected_population and alert.affected_population > 100_000:
        recs.append("Scale up laboratory diagnostic capacity in affected area.")
        recs.append("Establish community surveillance and contact tracing.")

    recs.append("Continue enhanced surveillance and report updates every 24 hours.")
    return recs


class AlertRouter:
    """Routes verified alerts to configured notification channels."""

    def __init__(self) -> None:
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=10.0)
        return self._client

    async def route(self, alert: VerifiedAlert) -> None:
        """Send alert to all configured channels concurrently."""
        tasks = []
        if settings.slack_webhook_url:
            tasks.append(self._send_slack(alert))
        if settings.smtp_host and settings.alert_email_recipients:
            tasks.append(self._send_email(alert))
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for r in results:
                if isinstance(r, Exception):
                    logger.error("alert_routing_error", error=str(r))

    async def _send_slack(self, alert: VerifiedAlert) -> None:
        """Send alert to Slack webhook."""
        client = await self._get_client()
        emoji = {"low": ":information_source:", "medium": ":warning:", "high": ":rotating_light:", "critical": ":skull:"}
        payload = {
            "text": f"{emoji.get(alert.risk_level, ':warning:')} *HealthGuard Alert [{alert.risk_level.upper()}]*",
            "blocks": [
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f"*{alert.risk_level.upper()} ALERT* | {alert.country} / {alert.region}\n"
                            f"Pathogen: {alert.pathogen or 'Unknown'}\n"
                            f"Consensus: {alert.consensus_score:.0%} ({len(alert.confirmed_by)} agents)\n"
                            f"ID: `{alert.id}`"
                        ),
                    },
                }
            ],
        }
        resp = await client.post(settings.slack_webhook_url, json=payload)
        resp.raise_for_status()
        logger.info("slack_alert_sent", alert_id=alert.id)

    async def _send_email(self, alert: VerifiedAlert) -> None:
        """Send alert via email using SMTP (stub - requires smtplib in production)."""
        logger.info(
            "email_alert_queued",
            alert_id=alert.id,
            recipients=settings.alert_email_recipients,
        )

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()


alert_router = AlertRouter()
