"""
CDC Morbidity and Mortality Weekly Report (MMWR) monitor.

Parses CDC MMWR RSS feed and website for disease surveillance updates.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import feedparser
import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.base_agent import BaseAgent
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

CDC_MMWR_RSS = "https://www.cdc.gov/mmwr/mmwr.xml"
CDC_HEALTH_ALERT_RSS = "https://emergency.cdc.gov/han/han.xml"
CDC_TRAVEL_NOTICES_RSS = "https://wwwnc.cdc.gov/travel/rss/travel_notices.xml"

OUTBREAK_PATTERNS = re.compile(
    r"(outbreak|epidemic|cluster|increased\s+(?:incidence|cases)|public\s+health\s+emergency|"
    r"disease\s+investigation|health\s+alert|advisory)",
    re.IGNORECASE,
)


class CDCAgent(BaseAgent):
    """Monitors CDC MMWR and Health Alert Network for outbreak signals."""

    name = "cdc_agent"
    category = "ingestion"
    description = "CDC MMWR and Health Alert Network monitor"

    def __init__(self) -> None:
        super().__init__()
        self._seen_ids: set[str] = set()

    def _parse_feed(self, feed_url: str) -> list[dict[str, Any]]:
        """Parse an RSS feed synchronously via feedparser."""
        try:
            feed = feedparser.parse(feed_url)
            return feed.entries
        except Exception as exc:
            self.log.warning("cdc_feed_parse_error", url=feed_url, error=str(exc))
            return []

    def _severity_from_entry(self, title: str, summary: str) -> tuple[str, float]:
        text = (title + " " + summary).lower()
        if any(kw in text for kw in ["emergency", "level 1", "watch", "critical alert", "han"]):
            return "critical", 0.85
        if OUTBREAK_PATTERNS.search(text):
            return "warning", 0.70
        return "watch", 0.50

    def _extract_country_region(self, text: str) -> tuple[str, str]:
        """Rough extraction — CDC reports are primarily US-based."""
        if "international" in text.lower() or "global" in text.lower():
            return "Multiple", "Global"
        us_state = re.search(
            r"\b(Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|"
            r"Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|"
            r"Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|"
            r"Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|"
            r"New Hampshire|New Jersey|New Mexico|New York|North Carolina|"
            r"North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|"
            r"South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|"
            r"Virginia|Washington|West Virginia|Wisconsin|Wyoming)\b",
            text,
            re.IGNORECASE,
        )
        if us_state:
            return "United States", f"US/{us_state.group(1)}"
        return "United States", "United States"

    async def run(self) -> list[OutbreakSignal]:
        """Parse CDC RSS feeds and return outbreak signals."""
        signals: list[OutbreakSignal] = []

        feed_urls = [CDC_MMWR_RSS, CDC_HEALTH_ALERT_RSS, CDC_TRAVEL_NOTICES_RSS]

        for feed_url in feed_urls:
            entries = self._parse_feed(feed_url)
            self.log.info("cdc_entries_fetched", url=feed_url, count=len(entries))

            for entry in entries[:15]:
                title = getattr(entry, "title", "")
                summary = getattr(entry, "summary", "") or getattr(entry, "description", "")
                link = getattr(entry, "link", "")
                published = getattr(entry, "published", "")

                signal_id = hashlib.md5(link.encode()).hexdigest()[:12]
                if signal_id in self._seen_ids:
                    continue
                self._seen_ids.add(signal_id)

                text = f"{title} {summary}"
                if not OUTBREAK_PATTERNS.search(text) and "han" not in feed_url.lower():
                    continue

                severity, confidence = self._severity_from_entry(title, summary)
                country, region = self._extract_country_region(text)

                signal = OutbreakSignal(
                    id=f"cdc_{signal_id}",
                    source="CDC MMWR / HAN",
                    agent_name=self.name,
                    pathogen=self._extract_pathogen(text),
                    region=region,
                    country=country,
                    severity=severity,
                    confidence=confidence,
                    raw_text=text[:500],
                    sources=[link],
                    metadata={"feed": feed_url, "published": published},
                )
                signals.append(signal)

        return signals

    def _extract_pathogen(self, text: str) -> str | None:
        pathogens = [
            "COVID-19", "influenza", "RSV", "norovirus", "salmonella",
            "E. coli", "listeria", "campylobacter", "measles", "mumps",
            "pertussis", "hepatitis A", "hepatitis B", "hepatitis C",
            "syphilis", "gonorrhea", "HIV", "tuberculosis", "mpox",
        ]
        text_lower = text.lower()
        for p in pathogens:
            if p.lower() in text_lower:
                return p
        return None
