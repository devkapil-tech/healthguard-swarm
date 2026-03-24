"""
Alert generation and routing agent.

Reads verified alerts from swarm memory, determines routing priority,
and dispatches to configured notification channels (Slack, email, PagerDuty).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import structlog

from agents.base_agent import BaseAgent
from agents.swarm_memory import swarm_memory
from core.alerts import alert_router
from core.models import OutbreakSignal, VerifiedAlert

logger = structlog.get_logger(__name__)


class AlertAgent(BaseAgent):
    """Dispatches verified alerts to notification channels."""

    name = "alert_agent"
    category = "reporting"
    description = "Alert generation and multi-channel routing"

    def __init__(self) -> None:
        super().__init__()
        self._dispatched_ids: set[str] = set()

    async def run(self) -> list[OutbreakSignal]:
        """Check for new verified alerts and route them."""
        active_alerts = swarm_memory.list_alerts(active_only=True)
        new_alerts = [a for a in active_alerts if a.get("id") not in self._dispatched_ids]

        self.log.info("alert_dispatch_check", new=len(new_alerts), total=len(active_alerts))

        for alert_data in new_alerts:
            try:
                alert = VerifiedAlert.model_validate(alert_data)

                # Only dispatch HIGH or CRITICAL alerts proactively
                if alert.risk_level not in ("high", "critical"):
                    self._dispatched_ids.add(alert.id)
                    continue

                await alert_router.route(alert)
                self._dispatched_ids.add(alert.id)

                self.log.info(
                    "alert_dispatched",
                    alert_id=alert.id,
                    risk_level=alert.risk_level,
                    country=alert.country,
                )
            except Exception as exc:
                self.log.error("alert_dispatch_error", error=str(exc))

        return []
