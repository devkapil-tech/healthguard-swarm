"""
Drug shortage early warning agent.

Monitors FDA Drug Shortage Database and WHO Essential Medicines alerts
for supply disruptions that can signal or amplify disease outbreaks.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.base_agent import BaseAgent
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

FDA_SHORTAGE_URL = "https://api.fda.gov/drug/shortages.json"
WHO_ESSENTIAL_MEDICINES_URL = "https://www.who.int/medicines/publications/essentialmedicines/en/"

# Drugs whose shortage indicates potential outbreak
OUTBREAK_INDICATOR_DRUGS = {
    "ciprofloxacin": "cholera/typhoid",
    "doxycycline": "plague/leptospirosis",
    "oral rehydration salts": "cholera/diarrheal disease",
    "artemether": "malaria",
    "lumefantrine": "malaria",
    "chloramphenicol": "meningitis",
    "ceftriaxone": "meningitis/sepsis",
    "ribavirin": "lassa fever/hantavirus",
    "favipiravir": "ebola/influenza",
    "oseltamivir": "influenza",
    "vaccine": "vaccine-preventable disease",
}


class DrugShortageAgent(BaseAgent):
    """Monitors drug supply chains for shortage signals tied to disease outbreaks."""

    name = "drug_shortage_agent"
    category = "analysis"
    description = "Drug shortage early warning system"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _fetch_fda_shortages(self, drug_name: str) -> list[dict[str, Any]]:
        """Query FDA Drug Shortage API for a specific drug."""
        params = {
            "search": f'generic_name:"{drug_name}"',
            "limit": 10,
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(FDA_SHORTAGE_URL, params=params)
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
            return data.get("results", [])

    def _shortage_to_signal(
        self,
        drug_name: str,
        shortage_records: list[dict[str, Any]],
        associated_disease: str,
    ) -> OutbreakSignal | None:
        """Convert FDA shortage record to an OutbreakSignal."""
        if not shortage_records:
            return None

        # Assess severity based on shortage status
        statuses = [r.get("status", "").lower() for r in shortage_records]
        shortage_text = "; ".join(
            f"{r.get('generic_name', drug_name)}: {r.get('status', 'unknown')}"
            for r in shortage_records[:3]
        )

        if any("current" in s for s in statuses):
            severity, confidence = "warning", 0.68
        elif any("resolved" in s for s in statuses):
            severity, confidence = "watch", 0.45
        else:
            severity, confidence = "watch", 0.40

        return OutbreakSignal(
            source="FDA Drug Shortage Database",
            agent_name=self.name,
            pathogen=associated_disease,
            region="Global",
            country="United States",
            severity=severity,
            confidence=confidence,
            raw_text=f"Drug shortage indicator for {associated_disease}: {shortage_text}",
            sources=["https://www.accessdata.fda.gov/scripts/drugshortages/"],
            metadata={
                "drug": drug_name,
                "associated_disease": associated_disease,
                "shortage_count": len(shortage_records),
            },
        )

    async def run(self) -> list[OutbreakSignal]:
        """Check FDA shortage database for outbreak-indicator drugs."""
        signals: list[OutbreakSignal] = []

        # Query all drugs concurrently
        drug_names = list(OUTBREAK_INDICATOR_DRUGS.keys())
        tasks = [self._fetch_fda_shortages(drug) for drug in drug_names]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for drug_name, result in zip(drug_names, results):
            if isinstance(result, Exception):
                self.log.debug("drug_shortage_query_error", drug=drug_name, error=str(result))
                continue

            if result:
                associated = OUTBREAK_INDICATOR_DRUGS[drug_name]
                signal = self._shortage_to_signal(drug_name, result, associated)
                if signal:
                    signals.append(signal)
                    self.log.info("drug_shortage_detected", drug=drug_name, associated=associated)

        self.log.info("drug_shortage_signals", count=len(signals))
        return signals
