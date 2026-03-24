"""
ProMED, HealthMap and other health RSS feed aggregator agent.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any

import feedparser
import structlog

from agents.base_agent import BaseAgent
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

HEALTH_RSS_FEEDS = [
    {
        "name": "ProMED",
        "url": "https://promedmail.org/promed-post/feed/",
        "confidence_boost": 0.15,
    },
    {
        "name": "HealthMap",
        "url": "https://healthmap.org/rss/allAlerts.rss",
        "confidence_boost": 0.10,
    },
    {
        "name": "ReliefWeb Health",
        "url": "https://reliefweb.int/updates/rss.xml?search=health+outbreak",
        "confidence_boost": 0.05,
    },
    {
        "name": "CDC Traveler Health Notices",
        "url": "https://wwwnc.cdc.gov/travel/rss/travel_notices.xml",
        "confidence_boost": 0.12,
    },
    {
        "name": "ECDC Epidemic Intelligence",
        "url": "https://www.ecdc.europa.eu/en/news-events/epidemic-intelligence-issues.xml",
        "confidence_boost": 0.13,
    },
]

SEVERITY_MAP = {
    "critical": ["ebola", "plague", "marburg", "bioterror", "mass death", "level 3 alert"],
    "warning": ["outbreak", "epidemic", "alert", "cholera", "dengue", "meningitis", "lassa"],
    "watch": ["disease", "illness", "cluster", "cases", "surveillance"],
}

COUNTRY_RE = re.compile(
    r"\b(Congo|DRC|Nigeria|Sudan|Ethiopia|Uganda|Kenya|Guinea|"
    r"Sierra Leone|Liberia|Pakistan|India|China|Brazil|Indonesia|"
    r"Haiti|Yemen|Somalia|Myanmar|Bangladesh|Philippines|Vietnam)\b",
    re.IGNORECASE,
)


class RSSAgent(BaseAgent):
    """Aggregates health outbreak signals from ProMED, HealthMap, and other RSS feeds."""

    name = "rss_agent"
    category = "ingestion"
    description = "ProMED / HealthMap RSS feed aggregator"

    def __init__(self) -> None:
        super().__init__()
        self._seen_ids: set[str] = set()

    def _classify(self, text: str, confidence_boost: float) -> tuple[str, float]:
        text_lower = text.lower()
        for severity, keywords in SEVERITY_MAP.items():
            if any(kw in text_lower for kw in keywords):
                base = {"critical": 0.80, "warning": 0.65, "watch": 0.45}[severity]
                return severity, min(base + confidence_boost, 0.97)
        return "watch", 0.30 + confidence_boost

    def _extract_country(self, text: str) -> str:
        m = COUNTRY_RE.search(text)
        if m:
            country = m.group(1)
            return "Democratic Republic of the Congo" if country in ("Congo", "DRC") else country
        return "Unknown"

    async def run(self) -> list[OutbreakSignal]:
        """Parse all configured RSS feeds and return signals."""
        signals: list[OutbreakSignal] = []

        for feed_cfg in HEALTH_RSS_FEEDS:
            feed_name = feed_cfg["name"]
            feed_url = feed_cfg["url"]
            boost = feed_cfg["confidence_boost"]

            try:
                feed = feedparser.parse(feed_url)
                entries = feed.entries
                self.log.info("rss_feed_parsed", feed=feed_name, count=len(entries))
            except Exception as exc:
                self.log.warning("rss_feed_error", feed=feed_name, error=str(exc))
                continue

            for entry in entries[:20]:
                title = getattr(entry, "title", "")
                summary = getattr(entry, "summary", "") or ""
                link = getattr(entry, "link", "")
                text = f"{title} {summary}"

                entry_id = hashlib.md5((link or text[:100]).encode()).hexdigest()[:12]
                if entry_id in self._seen_ids:
                    continue
                self._seen_ids.add(entry_id)

                severity, confidence = self._classify(text, boost)
                if confidence < 0.3:
                    continue

                country = self._extract_country(text)

                signal = OutbreakSignal(
                    id=f"rss_{feed_name.lower().replace(' ', '_')}_{entry_id}",
                    source=feed_name,
                    agent_name=self.name,
                    pathogen=self._extract_pathogen(text),
                    region="Unknown",
                    country=country,
                    severity=severity,
                    confidence=confidence,
                    raw_text=text[:500],
                    sources=[link] if link else [],
                    metadata={"feed": feed_name, "feed_url": feed_url},
                )
                signals.append(signal)

        self.log.info("rss_total_signals", count=len(signals))
        return signals

    def _extract_pathogen(self, text: str) -> str | None:
        pathogens = [
            "ebola", "marburg", "cholera", "plague", "dengue", "yellow fever",
            "lassa", "mpox", "polio", "measles", "meningitis", "typhoid",
            "influenza", "COVID", "SARS", "MERS", "nipah", "hendra",
        ]
        text_lower = text.lower()
        for p in pathogens:
            if p.lower() in text_lower:
                return p
        return None
