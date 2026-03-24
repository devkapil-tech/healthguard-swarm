"""
Human mobility pattern analysis agent.

Analyzes public mobility data (Apple/Google COVID mobility reports,
air travel data) to identify patterns consistent with outbreak spread.
Uses hf-mount dataset for cached mobility datasets.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Optional

import httpx
import structlog

from agents.base_agent import BaseAgent
from core.config import settings
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

MOBILITY_DATA_PATH = Path(os.environ.get("HF_DATA_MOUNT", str(settings.hf_data_mount))) / "mobility"

# Airports with high international traffic in outbreak-prone regions
HIGH_RISK_HUBS = [
    {"airport": "LOS", "city": "Lagos", "country": "Nigeria", "lat": 6.577, "lon": 3.321},
    {"airport": "NBO", "city": "Nairobi", "country": "Kenya", "lat": -1.319, "lon": 36.926},
    {"airport": "ADD", "city": "Addis Ababa", "country": "Ethiopia", "lat": 8.978, "lon": 38.799},
    {"airport": "KRT", "city": "Khartoum", "country": "Sudan", "lat": 15.589, "lon": 32.553},
    {"airport": "KIN", "city": "Kinshasa", "country": "DRC", "lat": -4.386, "lon": 15.445},
    {"airport": "DAC", "city": "Dhaka", "country": "Bangladesh", "lat": 23.844, "lon": 90.398},
    {"airport": "KHI", "city": "Karachi", "country": "Pakistan", "lat": 24.906, "lon": 67.161},
    {"airport": "DEL", "city": "Delhi", "country": "India", "lat": 28.556, "lon": 77.100},
    {"airport": "PEK", "city": "Beijing", "country": "China", "lat": 40.080, "lon": 116.584},
    {"airport": "JKT", "city": "Jakarta", "country": "Indonesia", "lat": -6.125, "lon": 106.655},
]


class MobilityAgent(BaseAgent):
    """Analyzes human mobility patterns for outbreak spread indicators."""

    name = "mobility_agent"
    category = "analysis"
    description = "Human mobility and air travel outbreak spread analysis"

    async def _check_flight_restrictions(self) -> list[dict[str, Any]]:
        """
        Check IATA/WHO travel restriction advisories.
        Uses a public API endpoint if available.
        """
        restrictions = []
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                # WHO travel advice RSS
                resp = await client.get(
                    "https://www.who.int/news/rss.xml",
                    headers={"User-Agent": "HealthGuard-Swarm/1.0"},
                    follow_redirects=True,
                )
                if resp.status_code == 200:
                    # Parse for travel restriction mentions
                    content = resp.text.lower()
                    for hub in HIGH_RISK_HUBS:
                        if hub["country"].lower() in content and (
                            "travel" in content and ("restriction" in content or "advisory" in content)
                        ):
                            restrictions.append({
                                "country": hub["country"],
                                "city": hub["city"],
                                "lat": hub["lat"],
                                "lon": hub["lon"],
                                "type": "travel_advisory",
                            })
        except Exception as exc:
            self.log.debug("flight_restriction_check_failed", error=str(exc))
        return restrictions

    def _load_mobility_datasets(self) -> list[dict[str, Any]]:
        """Load mobility anomaly data from hf-mount dataset."""
        anomalies = []
        if not MOBILITY_DATA_PATH.exists():
            self.log.debug("mobility_data_not_mounted", path=str(MOBILITY_DATA_PATH))
            return anomalies

        for json_file in MOBILITY_DATA_PATH.glob("*.json"):
            try:
                import json
                data = json.loads(json_file.read_text())
                anomalies.extend(data if isinstance(data, list) else [data])
            except Exception as exc:
                self.log.warning("mobility_file_read_error", file=str(json_file), error=str(exc))

        return anomalies

    def _anomaly_to_signal(self, anomaly: dict[str, Any]) -> Optional[OutbreakSignal]:
        """Convert a mobility anomaly record to an OutbreakSignal."""
        country = anomaly.get("country", "Unknown")
        region = anomaly.get("region", "Unknown")
        anomaly_type = anomaly.get("type", "unknown")
        magnitude = float(anomaly.get("magnitude", 0.0))
        description = anomaly.get("description", "")

        if magnitude < 0.3:
            return None

        severity = "critical" if magnitude >= 0.8 else "warning" if magnitude >= 0.5 else "watch"

        return OutbreakSignal(
            source="Mobility Analysis",
            agent_name=self.name,
            pathogen=None,
            region=region,
            country=country,
            lat=anomaly.get("lat"),
            lon=anomaly.get("lon"),
            severity=severity,
            confidence=min(magnitude * 0.9, 0.9),
            raw_text=f"Mobility anomaly ({anomaly_type}): {description}",
            sources=anomaly.get("sources", []),
            metadata={"anomaly_type": anomaly_type, "magnitude": magnitude},
        )

    async def run(self) -> list[OutbreakSignal]:
        """Analyze mobility patterns and return outbreak signals."""
        signals: list[OutbreakSignal] = []

        # Run checks concurrently
        restrictions, = await asyncio.gather(
            self._check_flight_restrictions(),
        )

        # Convert travel restrictions to signals
        for restriction in restrictions:
            signal = OutbreakSignal(
                source="WHO Travel Advisory",
                agent_name=self.name,
                region=restriction.get("city", "Unknown"),
                country=restriction["country"],
                lat=restriction.get("lat"),
                lon=restriction.get("lon"),
                severity="warning",
                confidence=0.72,
                raw_text=f"Travel advisory detected for {restriction['country']}",
                sources=["https://www.who.int/ith/en/"],
            )
            signals.append(signal)

        # Load any cached mobility anomalies from hf-mount
        cached_anomalies = self._load_mobility_datasets()
        for anomaly in cached_anomalies:
            signal = self._anomaly_to_signal(anomaly)
            if signal:
                signals.append(signal)

        self.log.info("mobility_signals_found", count=len(signals))
        return signals
