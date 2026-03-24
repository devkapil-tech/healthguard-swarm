"""
Climate-disease correlation analysis agent.

Correlates climate anomalies (temperature spikes, flooding, drought)
with historically disease-prone conditions to generate early warnings.
Uses Open-Meteo API (free, no auth) for climate data.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.base_agent import BaseAgent
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

# Regions with known climate-disease relationships
CLIMATE_DISEASE_HOTSPOTS = [
    {
        "name": "Sahel Belt",
        "lat": 13.5,
        "lon": 13.0,
        "country": "Nigeria",
        "region": "West Africa",
        "disease_risk": {"meningitis": "high_temp_dry", "malaria": "rainfall"},
    },
    {
        "name": "Congo Basin",
        "lat": -2.0,
        "lon": 22.0,
        "country": "Democratic Republic of the Congo",
        "region": "Central Africa",
        "disease_risk": {"ebola": "dry_season", "cholera": "flooding"},
    },
    {
        "name": "Bangladesh Delta",
        "lat": 23.5,
        "lon": 90.4,
        "country": "Bangladesh",
        "region": "South Asia",
        "disease_risk": {"cholera": "flooding", "dengue": "rainfall"},
    },
    {
        "name": "Mekong Delta",
        "lat": 10.0,
        "lon": 105.8,
        "country": "Vietnam",
        "region": "Southeast Asia",
        "disease_risk": {"dengue": "rainfall", "H5N1": "flooding"},
    },
    {
        "name": "Horn of Africa",
        "lat": 8.0,
        "lon": 42.0,
        "country": "Ethiopia",
        "region": "East Africa",
        "disease_risk": {"cholera": "flooding", "malaria": "rainfall"},
    },
]


class ClimateAgent(BaseAgent):
    """Correlates climate anomalies with disease outbreak risk."""

    name = "climate_agent"
    category = "analysis"
    description = "Climate-disease correlation early warning system"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _fetch_climate_data(self, lat: float, lon: float) -> dict[str, Any]:
        """Fetch 7-day climate forecast from Open-Meteo."""
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max",
            "timezone": "auto",
            "forecast_days": 7,
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(OPEN_METEO_URL, params=params)
            resp.raise_for_status()
            return resp.json()

    def _detect_climate_anomaly(
        self,
        climate_data: dict[str, Any],
        disease_risk: dict[str, str],
    ) -> list[tuple[str, float, str]]:
        """
        Detect climate anomalies and match to disease risk.

        Returns:
            List of (disease, confidence, description) tuples.
        """
        findings = []
        daily = climate_data.get("daily", {})
        temps_max = daily.get("temperature_2m_max", [])
        precip = daily.get("precipitation_sum", [])

        if not temps_max or not precip:
            return findings

        avg_temp = sum(temps_max) / len(temps_max)
        total_precip = sum(precip)

        for disease, trigger in disease_risk.items():
            if trigger == "high_temp_dry" and avg_temp > 38 and total_precip < 2:
                findings.append((disease, 0.72, f"High temp ({avg_temp:.1f}°C) + dry conditions"))
            elif trigger == "rainfall" and total_precip > 50:
                findings.append((disease, 0.65, f"Heavy rainfall ({total_precip:.1f}mm/week)"))
            elif trigger == "flooding" and total_precip > 100:
                findings.append((disease, 0.78, f"Flooding risk: {total_precip:.1f}mm rainfall"))
            elif trigger == "dry_season" and avg_temp > 32 and total_precip < 5:
                findings.append((disease, 0.60, f"Dry season conditions at {avg_temp:.1f}°C"))

        return findings

    async def run(self) -> list[OutbreakSignal]:
        """Analyze climate data for all hotspots and generate signals."""
        signals: list[OutbreakSignal] = []

        climate_tasks = [
            self._fetch_climate_data(hs["lat"], hs["lon"])
            for hs in CLIMATE_DISEASE_HOTSPOTS
        ]
        climate_results = await asyncio.gather(*climate_tasks, return_exceptions=True)

        for hotspot, result in zip(CLIMATE_DISEASE_HOTSPOTS, climate_results):
            if isinstance(result, Exception):
                self.log.warning("climate_fetch_error", hotspot=hotspot["name"], error=str(result))
                continue

            anomalies = self._detect_climate_anomaly(result, hotspot["disease_risk"])
            for disease, confidence, description in anomalies:
                severity = "warning" if confidence >= 0.7 else "watch"
                signal = OutbreakSignal(
                    source="Climate-Disease Correlation",
                    agent_name=self.name,
                    pathogen=disease.title(),
                    region=hotspot["region"],
                    country=hotspot["country"],
                    lat=hotspot["lat"],
                    lon=hotspot["lon"],
                    severity=severity,
                    confidence=confidence,
                    raw_text=f"Climate trigger for {disease} in {hotspot['name']}: {description}",
                    sources=["https://api.open-meteo.com"],
                    metadata={
                        "hotspot": hotspot["name"],
                        "trigger": description,
                        "disease": disease,
                    },
                )
                signals.append(signal)

        self.log.info("climate_signals_found", count=len(signals))
        return signals
