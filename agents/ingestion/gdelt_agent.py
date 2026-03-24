"""
GDELT 2.0 GKG API integration agent.

Monitors GDELT Global Knowledge Graph for health-related events,
clusters geographic signals, and returns OutbreakSignals.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.base_agent import BaseAgent
from core.config import settings
from core.geo import cluster_signals_by_proximity
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

GDELT_GKG_ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"

# Health-related GDELT themes
HEALTH_THEMES = [
    "HEALTH",
    "DISEASE",
    "EPIDEMIC",
    "PANDEMIC",
    "MEDICAL",
    "WB_696_HEALTH_SERVICES",
    "TAX_DISEASE",
    "CRISISLEX_T01_MEDICAL",
]

SEVERITY_KEYWORDS = {
    "critical": ["ebola", "plague", "marburg", "pandemic", "mass casualty", "bioterror"],
    "warning": ["outbreak", "epidemic", "cholera", "dengue", "yellow fever", "lassa", "measles", "mpox"],
    "watch": ["disease", "illness", "infection", "virus", "bacteria"],
}


class GDELTAgent(BaseAgent):
    """Monitors GDELT for health-related event signals."""

    name = "gdelt_agent"
    category = "ingestion"
    description = "GDELT 2.0 GKG health event monitoring"

    def _classify_severity(self, text: str) -> tuple[str, float]:
        text_lower = text.lower()
        for severity, keywords in SEVERITY_KEYWORDS.items():
            if any(kw in text_lower for kw in keywords):
                return severity, {"critical": 0.8, "warning": 0.65, "watch": 0.45}[severity]
        return "watch", 0.35

    def _build_query_url(self, query: str, max_records: int = 250) -> str:
        params = {
            "query": query,
            "mode": "ArtList",
            "maxrecords": str(max_records),
            "format": "json",
            "timespan": "1440",  # last 24 hours
        }
        return f"{GDELT_GKG_ENDPOINT}?{urlencode(params)}"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=15))
    async def _fetch_gdelt(self, query: str) -> dict[str, Any]:
        url = self._build_query_url(query)
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()

    async def run(self) -> list[OutbreakSignal]:
        """Fetch GDELT articles related to health events and extract signals."""
        signals: list[OutbreakSignal] = []

        # Query GDELT for multiple health themes concurrently
        queries = [
            "disease outbreak",
            "epidemic alert",
            "health emergency",
            "virus spread",
            "cholera dengue ebola",
        ]

        tasks = [self._fetch_gdelt(q) for q in queries]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        seen_urls: set[str] = set()

        for query, result in zip(queries, results):
            if isinstance(result, Exception):
                self.log.warning("gdelt_query_failed", query=query, error=str(result))
                continue

            articles = result.get("articles", [])
            self.log.info("gdelt_articles_fetched", query=query, count=len(articles))

            for article in articles:
                url = article.get("url", "")
                if url in seen_urls:
                    continue
                seen_urls.add(url)

                title = article.get("title", "")
                seendate = article.get("seendate", "")
                domain = article.get("domain", "")
                sourcecountry = article.get("sourcecountry", "")
                sourcelang = article.get("language", "en")

                text = title
                severity, confidence = self._classify_severity(text)

                # GDELT doesn't always have coordinates; use source country
                signal = OutbreakSignal(
                    source="GDELT GKG",
                    agent_name=self.name,
                    pathogen=self._extract_pathogen(text),
                    region=sourcecountry or "Unknown",
                    country=sourcecountry or "Unknown",
                    severity=severity,
                    confidence=confidence,
                    raw_text=text[:500],
                    sources=[url] if url else [domain],
                    metadata={
                        "gdelt_query": query,
                        "seen_date": seendate,
                        "language": sourcelang,
                    },
                )
                signals.append(signal)

        self.log.info("gdelt_total_signals", count=len(signals))
        return signals

    def _extract_pathogen(self, text: str) -> str | None:
        """Attempt to extract pathogen name from article text."""
        pathogens = [
            "ebola", "marburg", "mpox", "monkeypox", "cholera", "plague",
            "yellow fever", "dengue", "lassa fever", "measles", "polio",
            "influenza", "h5n1", "h1n1", "sars", "mers", "covid",
            "tuberculosis", "meningitis", "typhoid",
        ]
        text_lower = text.lower()
        for p in pathogens:
            if p in text_lower:
                return p.title()
        return None
