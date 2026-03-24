"""
WHO Disease Outbreak News (DON) scraper agent.

Scrapes https://www.who.int/emergencies/disease-outbreak-news for new outbreak
reports and converts them into OutbreakSignal objects.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Optional
from urllib.parse import urljoin

import httpx
import structlog
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.base_agent import BaseAgent
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

WHO_DON_URL = "https://www.who.int/emergencies/disease-outbreak-news"
WHO_BASE = "https://www.who.int"

# Known severity keywords
CRITICAL_KEYWORDS = {"ebola", "plague", "marburg", "mpox", "monkeypox", "pandemic", "cholera outbreak"}
WARNING_KEYWORDS = {"yellow fever", "dengue", "lassa", "meningitis", "polio"}

# Country → (lat, lon) lookup (abbreviated for common outbreak regions)
COUNTRY_COORDS: dict[str, tuple[float, float]] = {
    "Democratic Republic of the Congo": (-4.0383, 21.7587),
    "Nigeria": (9.082, 8.6753),
    "Sudan": (12.8628, 30.2176),
    "Ethiopia": (9.145, 40.4897),
    "Uganda": (1.3733, 32.2903),
    "Kenya": (-0.0236, 37.9062),
    "Guinea": (9.9456, -11.1874),
    "Sierra Leone": (8.4606, -11.7799),
    "Liberia": (6.4281, -9.4295),
    "Pakistan": (30.3753, 69.3451),
    "India": (20.5937, 78.9629),
    "China": (35.8617, 104.1954),
    "Brazil": (-14.235, -51.9253),
    "Indonesia": (-0.7893, 113.9213),
}


class WHOAgent(BaseAgent):
    """Scrapes WHO Disease Outbreak News for new outbreak reports."""

    name = "who_agent"
    category = "ingestion"
    description = "WHO Disease Outbreak News scraper"

    def __init__(self) -> None:
        super().__init__()
        self._seen_ids: set[str] = set()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _fetch_page(self, url: str) -> str:
        async with httpx.AsyncClient(
            timeout=20.0,
            headers={"User-Agent": "HealthGuard-Swarm/1.0 (+https://github.com/devkapil-tech/healthguard-swarm)"},
            follow_redirects=True,
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.text

    def _parse_country(self, text: str) -> tuple[str, str]:
        """Extract country name and region from article text."""
        for country in COUNTRY_COORDS:
            if country.lower() in text.lower():
                return country, "Africa"
        # Fallback: try to find a country-like proper noun after "in " or "from "
        match = re.search(r"(?:in|from)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", text)
        if match:
            return match.group(1), "Unknown"
        return "Unknown", "Unknown"

    def _infer_severity(self, title: str, summary: str) -> str:
        text = (title + " " + summary).lower()
        if any(kw in text for kw in CRITICAL_KEYWORDS):
            return "critical"
        if any(kw in text for kw in WARNING_KEYWORDS):
            return "warning"
        return "watch"

    def _extract_pathogen(self, title: str) -> Optional[str]:
        """Extract disease/pathogen name from article title."""
        # Strip common prefixes
        title = re.sub(r"^(Disease outbreak|Outbreak of|Update on)\s+[-–]\s+", "", title, flags=re.IGNORECASE)
        # Return first meaningful phrase
        if " - " in title:
            return title.split(" - ")[0].strip()
        return title.strip()[:80] or None

    async def run(self) -> list[OutbreakSignal]:
        """Scrape WHO DON listing page and return new signals."""
        signals: list[OutbreakSignal] = []

        try:
            html = await self._fetch_page(WHO_DON_URL)
        except Exception as exc:
            self.log.error("who_fetch_failed", error=str(exc))
            return signals

        soup = BeautifulSoup(html, "lxml")

        # WHO DON uses a list of article cards
        articles = soup.select("a.don-list-item, a[href*='/disease-outbreak-news/item']")
        if not articles:
            # Fallback selector
            articles = soup.find_all("a", href=re.compile(r"/disease-outbreak-news/"))

        self.log.info("who_articles_found", count=len(articles))

        for article in articles[:20]:  # Process latest 20
            try:
                title = article.get_text(strip=True)
                href = article.get("href", "")
                if not href or not title:
                    continue

                url = urljoin(WHO_BASE, href)
                signal_id = hashlib.md5(url.encode()).hexdigest()[:12]

                if signal_id in self._seen_ids:
                    continue
                self._seen_ids.add(signal_id)

                country, region = self._parse_country(title)
                coords = COUNTRY_COORDS.get(country)
                lat = coords[0] if coords else None
                lon = coords[1] if coords else None
                pathogen = self._extract_pathogen(title)
                severity = self._infer_severity(title, "")
                confidence = 0.85 if severity == "critical" else 0.7 if severity == "warning" else 0.55

                signal = OutbreakSignal(
                    id=f"who_{signal_id}",
                    source="WHO Disease Outbreak News",
                    agent_name=self.name,
                    pathogen=pathogen,
                    region=region,
                    country=country,
                    lat=lat,
                    lon=lon,
                    severity=severity,
                    confidence=confidence,
                    raw_text=title,
                    sources=[url],
                )
                signals.append(signal)

            except Exception as exc:
                self.log.warning("who_article_parse_error", error=str(exc))

        self.log.info("who_signals_extracted", count=len(signals))
        return signals
