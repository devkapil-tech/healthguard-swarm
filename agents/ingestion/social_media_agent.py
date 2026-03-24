"""
Social media health signal monitoring agent.

Monitors Twitter/X and Reddit for early-warning health signals using
keyword-based search and semantic scoring. Falls back to Reddit-only
when Twitter bearer token is not configured.
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime
from typing import Any, Optional

import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.base_agent import BaseAgent
from core.config import settings
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

REDDIT_SEARCH_URL = "https://www.reddit.com/search.json"
TWITTER_SEARCH_URL = "https://api.twitter.com/2/tweets/search/recent"

HEALTH_SUBREDDITS = [
    "r/health",
    "r/epidemiology",
    "r/medicine",
    "r/GlobalHealth",
    "r/outbreak",
    "r/publichealth",
]

ALARM_KEYWORDS = [
    "outbreak", "epidemic", "spread rapidly", "mass infection",
    "hospital overwhelmed", "emergency declaration", "quarantine",
    "ebola", "marburg", "plague", "cholera", "dengue", "mpox",
    "unexplained deaths", "cluster of cases", "novel virus",
]

COUNTRY_MENTIONS = re.compile(
    r"\b(Congo|Nigeria|Sudan|Ethiopia|Uganda|Kenya|India|China|"
    r"Pakistan|Bangladesh|Indonesia|Brazil|Haiti|Yemen|Somalia)\b",
    re.IGNORECASE,
)


class SocialMediaAgent(BaseAgent):
    """Monitors social media platforms for early-warning outbreak signals."""

    name = "social_media_agent"
    category = "ingestion"
    description = "Twitter/Reddit health signal monitoring"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _search_reddit(self, query: str, limit: int = 25) -> list[dict[str, Any]]:
        """Search Reddit using the public JSON API (no auth required)."""
        async with httpx.AsyncClient(
            timeout=15.0,
            headers={"User-Agent": "HealthGuard-Swarm/1.0"},
            follow_redirects=True,
        ) as client:
            params = {
                "q": query,
                "sort": "new",
                "t": "day",
                "limit": limit,
                "type": "link",
            }
            resp = await client.get(REDDIT_SEARCH_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
            return data.get("data", {}).get("children", [])

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=5))
    async def _search_twitter(self, query: str, max_results: int = 50) -> list[dict[str, Any]]:
        """Search Twitter recent tweets (requires bearer token)."""
        if not settings.twitter_bearer_token:
            return []

        async with httpx.AsyncClient(timeout=15.0) as client:
            headers = {"Authorization": f"Bearer {settings.twitter_bearer_token}"}
            params = {
                "query": f"{query} -is:retweet lang:en",
                "max_results": min(max_results, 100),
                "tweet.fields": "created_at,geo,lang,public_metrics",
                "expansions": "geo.place_id",
            }
            resp = await client.get(TWITTER_SEARCH_URL, headers=headers, params=params)
            resp.raise_for_status()
            return resp.json().get("data", [])

    def _score_post(self, text: str) -> tuple[float, str]:
        """
        Score a social media post for outbreak relevance.

        Returns:
            (confidence, severity) tuple.
        """
        text_lower = text.lower()
        keyword_hits = sum(1 for kw in ALARM_KEYWORDS if kw in text_lower)
        confidence = min(0.2 + keyword_hits * 0.12, 0.9)

        if keyword_hits >= 5:
            return confidence, "critical"
        if keyword_hits >= 3:
            return confidence, "warning"
        if keyword_hits >= 1:
            return confidence, "watch"
        return 0.1, "watch"

    def _extract_country(self, text: str) -> str:
        """Extract country mention from text."""
        match = COUNTRY_MENTIONS.search(text)
        return match.group(1) if match else "Unknown"

    async def run(self) -> list[OutbreakSignal]:
        """Run social media search and return signals."""
        signals: list[OutbreakSignal] = []

        queries = [
            "disease outbreak 2025",
            "epidemic health emergency",
            "virus spread quarantine",
            "unexplained illness cluster",
        ]

        # Gather Reddit results concurrently
        reddit_tasks = [self._search_reddit(q) for q in queries]
        twitter_tasks = [self._search_twitter(q) for q in queries]

        all_results = await asyncio.gather(
            *reddit_tasks, *twitter_tasks, return_exceptions=True
        )

        seen_texts: set[str] = set()

        for i, result in enumerate(all_results):
            platform = "Reddit" if i < len(queries) else "Twitter"
            if isinstance(result, Exception):
                self.log.warning("social_search_error", platform=platform, error=str(result))
                continue

            for item in result:
                try:
                    if platform == "Reddit":
                        post_data = item.get("data", {})
                        title = post_data.get("title", "")
                        selftext = post_data.get("selftext", "")
                        text = f"{title} {selftext}".strip()
                        post_url = f"https://reddit.com{post_data.get('permalink', '')}"
                        score = post_data.get("score", 0)
                    else:
                        text = item.get("text", "")
                        post_url = f"https://twitter.com/i/web/status/{item.get('id', '')}"
                        score = item.get("public_metrics", {}).get("retweet_count", 0)

                    if not text or text in seen_texts:
                        continue
                    seen_texts.add(text)

                    confidence, severity = self._score_post(text)
                    if confidence < 0.2:
                        continue

                    # Boost confidence for high-engagement posts
                    if score > 100:
                        confidence = min(confidence + 0.1, 0.95)

                    country = self._extract_country(text)

                    signal = OutbreakSignal(
                        source=f"{platform} Social Media",
                        agent_name=self.name,
                        pathogen=None,
                        region="Unknown",
                        country=country,
                        severity=severity,
                        confidence=confidence,
                        raw_text=text[:500],
                        sources=[post_url],
                        metadata={"platform": platform, "engagement_score": score},
                    )
                    signals.append(signal)

                except Exception as exc:
                    self.log.warning("social_item_parse_error", error=str(exc))

        self.log.info("social_signals_extracted", count=len(signals))
        return signals
