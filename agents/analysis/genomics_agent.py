"""
GISAID genomic sequence analysis agent.

Monitors GISAID and NCBI GenBank for newly submitted pathogen sequences
that indicate novel variants, accelerated mutation rates, or geographic spread.
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timedelta
from typing import Any, Optional
from urllib.parse import urlencode

import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.base_agent import BaseAgent
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

NCBI_NUCLEOTIDE_SEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_SUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

HIGH_PRIORITY_PATHOGENS = [
    "Ebolavirus", "Marburgvirus", "Nipah", "Hendra",
    "SARS-CoV-2", "MERS-CoV", "H5N1", "H7N9",
    "Yersinia pestis", "Vibrio cholerae O1",
    "Monkeypox virus", "Lassa virus",
]


class GenomicsAgent(BaseAgent):
    """Monitors genomic databases for novel pathogen variants indicating outbreak risk."""

    name = "genomics_agent"
    category = "analysis"
    description = "GISAID/NCBI genomic sequence outbreak monitor"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _search_ncbi(self, pathogen: str, days_back: int = 7) -> list[str]:
        """Search NCBI for recently submitted sequences for a pathogen."""
        mindate = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y/%m/%d")
        params = {
            "db": "nucleotide",
            "term": f'"{pathogen}"[organism] AND {mindate}[PDAT]:3000[PDAT]',
            "retmax": 10,
            "retmode": "json",
            "sort": "date",
            "tool": "HealthGuardSwarm",
            "email": "healthguard@example.com",
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(NCBI_NUCLEOTIDE_SEARCH, params=params)
            resp.raise_for_status()
            return resp.json().get("esearchresult", {}).get("idlist", [])

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _fetch_summaries(self, ids: list[str]) -> dict[str, Any]:
        """Fetch NCBI sequence summaries."""
        if not ids:
            return {}
        params = {
            "db": "nucleotide",
            "id": ",".join(ids),
            "retmode": "json",
            "tool": "HealthGuardSwarm",
            "email": "healthguard@example.com",
        }
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(NCBI_SUMMARY, params=params)
            resp.raise_for_status()
            return resp.json().get("result", {})

    def _sequence_to_signal(self, acc: str, summary: dict[str, Any], pathogen: str) -> OutbreakSignal:
        title = summary.get("title", "")
        source_info = summary.get("organism", pathogen)
        country = self._extract_country(title + " " + summary.get("subtype", ""))

        # Novel variant keywords increase severity
        text = title.lower()
        if any(kw in text for kw in ["novel", "new variant", "emergent", "mutation"]):
            severity, confidence = "critical", 0.82
        elif "outbreak" in text or "cluster" in text:
            severity, confidence = "warning", 0.72
        else:
            severity, confidence = "watch", 0.55

        return OutbreakSignal(
            id=f"ncbi_{acc}",
            source="NCBI GenBank",
            agent_name=self.name,
            pathogen=source_info or pathogen,
            region="Unknown",
            country=country,
            severity=severity,
            confidence=confidence,
            raw_text=title[:500],
            sources=[f"https://www.ncbi.nlm.nih.gov/nuccore/{acc}"],
            metadata={"accession": acc, "pathogen_query": pathogen},
        )

    def _extract_country(self, text: str) -> str:
        countries = [
            "China", "India", "Nigeria", "Congo", "Sudan", "Ethiopia",
            "Indonesia", "Pakistan", "Bangladesh", "Brazil", "USA",
            "Guinea", "Sierra Leone", "Liberia", "Uganda", "Kenya",
        ]
        for c in countries:
            if c.lower() in text.lower():
                return c
        return "Unknown"

    async def run(self) -> list[OutbreakSignal]:
        """Search for recent high-priority pathogen sequences."""
        signals: list[OutbreakSignal] = []

        # Search all pathogens concurrently
        search_tasks = [self._search_ncbi(p, days_back=14) for p in HIGH_PRIORITY_PATHOGENS]
        search_results = await asyncio.gather(*search_tasks, return_exceptions=True)

        pathogen_hits: dict[str, list[str]] = {}
        for pathogen, result in zip(HIGH_PRIORITY_PATHOGENS, search_results):
            if isinstance(result, list) and result:
                pathogen_hits[pathogen] = result
                self.log.info("genomics_sequences_found", pathogen=pathogen, count=len(result))

        if not pathogen_hits:
            return signals

        # Fetch summaries for all hits
        for pathogen, ids in pathogen_hits.items():
            summaries = await self._fetch_summaries(ids[:5])
            for acc_id, summary in summaries.items():
                if acc_id == "uids":
                    continue
                try:
                    signal = self._sequence_to_signal(acc_id, summary, pathogen)
                    signals.append(signal)
                except Exception as exc:
                    self.log.warning("genomics_signal_error", acc=acc_id, error=str(exc))

        return signals
