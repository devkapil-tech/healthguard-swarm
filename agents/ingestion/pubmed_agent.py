"""
PubMed rapid publication monitor.

Watches PubMed for newly-published papers on outbreak topics
using the NCBI E-utilities API (no API key required, but
NCBI_API_KEY in env speeds up queries).
"""

from __future__ import annotations

import asyncio
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import Any, Optional
from urllib.parse import urlencode

import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.base_agent import BaseAgent
from core.config import settings
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PUBMED_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

OUTBREAK_QUERIES = [
    "disease outbreak 2025",
    "epidemic emerging infectious disease",
    "novel pathogen cluster",
    "foodborne illness outbreak",
    "zoonotic disease spillover",
]


class PubMedAgent(BaseAgent):
    """Monitors PubMed for rapid publications on disease outbreaks."""

    name = "pubmed_agent"
    category = "ingestion"
    description = "PubMed rapid publication outbreak monitor"

    def __init__(self) -> None:
        super().__init__()
        self._ncbi_api_key: Optional[str] = os.environ.get("NCBI_API_KEY")

    def _build_params(self, extra: dict[str, Any]) -> dict[str, Any]:
        params: dict[str, Any] = {"retmode": "json", "tool": "HealthGuardSwarm", "email": "healthguard@example.com"}
        if self._ncbi_api_key:
            params["api_key"] = self._ncbi_api_key
        params.update(extra)
        return params

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _esearch(self, query: str, retmax: int = 20) -> list[str]:
        """Search PubMed and return list of PMIDs."""
        # Date filter: last 7 days
        mindate = (datetime.utcnow() - timedelta(days=7)).strftime("%Y/%m/%d")
        params = self._build_params({
            "db": "pubmed",
            "term": query,
            "retmax": retmax,
            "sort": "pub+date",
            "mindate": mindate,
            "datetype": "edat",
        })
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(PUBMED_ESEARCH, params=params)
            resp.raise_for_status()
            data = resp.json()
            return data.get("esearchresult", {}).get("idlist", [])

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _esummary(self, pmids: list[str]) -> dict[str, Any]:
        """Fetch article summaries for a list of PMIDs."""
        if not pmids:
            return {}
        params = self._build_params({
            "db": "pubmed",
            "id": ",".join(pmids),
        })
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(PUBMED_ESUMMARY, params=params)
            resp.raise_for_status()
            data = resp.json()
            return data.get("result", {})

    def _article_to_signal(self, pmid: str, article: dict[str, Any]) -> Optional[OutbreakSignal]:
        """Convert a PubMed article summary into an OutbreakSignal."""
        title = article.get("title", "")
        source_name = article.get("source", "PubMed")
        pub_date = article.get("pubdate", "")

        text = title.lower()
        severity = "watch"
        confidence = 0.55

        if any(kw in text for kw in ["novel", "emerging", "unprecedented", "rapid spread"]):
            severity = "warning"
            confidence = 0.65
        if any(kw in text for kw in ["outbreak", "epidemic", "mass casualty", "pandemic"]):
            severity = "warning"
            confidence = 0.70

        # Extract possible country/region from affiliation
        affiliation_list = article.get("affiliationinfo", [])
        country = "Unknown"
        if affiliation_list:
            affil_text = " ".join(a.get("affiliation", "") for a in affiliation_list)
            # Very rough country extraction
            for c in ["China", "India", "USA", "Nigeria", "Brazil", "Congo", "Pakistan", "Indonesia"]:
                if c in affil_text:
                    country = c
                    break

        return OutbreakSignal(
            id=f"pubmed_{pmid}",
            source="PubMed",
            agent_name=self.name,
            pathogen=None,
            region="Unknown",
            country=country,
            severity=severity,
            confidence=confidence,
            raw_text=title[:500],
            sources=[f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"],
            metadata={"pmid": pmid, "journal": source_name, "pub_date": pub_date},
        )

    async def run(self) -> list[OutbreakSignal]:
        """Search PubMed for recent outbreak publications."""
        signals: list[OutbreakSignal] = []

        search_tasks = [self._esearch(q, retmax=10) for q in OUTBREAK_QUERIES]
        search_results = await asyncio.gather(*search_tasks, return_exceptions=True)

        all_pmids: set[str] = set()
        for result in search_results:
            if isinstance(result, list):
                all_pmids.update(result)

        if not all_pmids:
            self.log.info("pubmed_no_pmids_found")
            return signals

        self.log.info("pubmed_pmids_found", count=len(all_pmids))

        # Fetch summaries in batches of 20
        pmid_list = list(all_pmids)
        summaries = await self._esummary(pmid_list[:40])

        for pmid in pmid_list:
            if pmid not in summaries:
                continue
            signal = self._article_to_signal(pmid, summaries[pmid])
            if signal:
                signals.append(signal)

        return signals
