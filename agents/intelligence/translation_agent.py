"""
Multi-language signal processing agent.

Detects and translates health signals from non-English sources
using HuggingFace translation models. Focuses on high-risk languages:
French (West/Central Africa), Portuguese (Brazil/Angola/Mozambique),
Arabic (Middle East/North Africa), Swahili (East Africa),
Chinese (Asia), Bahasa (Southeast Asia).
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import httpx
import structlog

from agents.base_agent import BaseAgent
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

# LibreTranslate public endpoint (fallback, rate-limited)
LIBRE_TRANSLATE_URL = "https://libretranslate.com/translate"

SUPPORTED_LANGUAGES = {
    "fr": "French",
    "pt": "Portuguese",
    "ar": "Arabic",
    "sw": "Swahili",
    "zh": "Chinese",
    "id": "Bahasa Indonesia",
    "am": "Amharic",
    "ha": "Hausa",
    "yo": "Yoruba",
    "ru": "Russian",
}

HEALTH_SOURCES_MULTILINGUAL = [
    {
        "name": "WHO AFRO",
        "url": "https://www.afro.who.int/health-topics/disease-outbreaks/outbreaks-and-other-emergencies-updates",
        "language": "fr",
    },
    {
        "name": "Ministère Santé DRC",
        "url": "https://www.sante.gouv.cd",
        "language": "fr",
    },
    {
        "name": "China CDC",
        "url": "https://www.chinacdc.cn/en/",
        "language": "zh",
    },
]

DISEASE_TERMS_MULTILINGUAL: dict[str, dict[str, str]] = {
    "épidémie": "fr",
    "flambée": "fr",
    "maladie": "fr",
    "epidemia": "pt",
    "doença": "pt",
    "وباء": "ar",
    "مرض": "ar",
    "janga": "sw",
    "ugonjwa": "sw",
    "疫情": "zh",
    "爆发": "zh",
    "wabah": "id",
    "penyakit": "id",
}


class TranslationAgent(BaseAgent):
    """Processes multilingual health signals and translates for English analysis."""

    name = "translation_agent"
    category = "intelligence"
    description = "Multi-language health signal detection and translation"

    def __init__(self) -> None:
        super().__init__()
        self._translator: Optional[Any] = None

    async def _get_translator(self) -> Optional[Any]:
        """Try to load a local translation model from hf-mount."""
        if self._translator is not None:
            return self._translator
        try:
            from transformers import pipeline
            self._translator = pipeline(
                "translation",
                model="Helsinki-NLP/opus-mt-mul-en",
                device=-1,
            )
        except Exception as exc:
            self.log.debug("translator_unavailable", error=str(exc))
            self._translator = None
        return self._translator

    async def _translate_text(self, text: str, source_lang: str) -> str:
        """Translate text to English using local model or LibreTranslate fallback."""
        translator = await self._get_translator()
        if translator:
            try:
                result = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: translator(text[:512], max_length=512)
                )
                return result[0]["translation_text"] if result else text
            except Exception:
                pass

        # Fallback: LibreTranslate (public, may be rate-limited)
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(
                    LIBRE_TRANSLATE_URL,
                    json={"q": text[:500], "source": source_lang, "target": "en"},
                )
                if resp.status_code == 200:
                    return resp.json().get("translatedText", text)
        except Exception as exc:
            self.log.debug("libretranslate_failed", error=str(exc))

        return text  # Return original if translation fails

    async def _fetch_multilingual_source(self, source: dict[str, Any]) -> list[OutbreakSignal]:
        """Fetch and parse a multilingual health source."""
        signals = []
        try:
            async with httpx.AsyncClient(
                timeout=15.0,
                headers={"User-Agent": "HealthGuard-Swarm/1.0"},
                follow_redirects=True,
            ) as client:
                resp = await client.get(source["url"])
                if resp.status_code != 200:
                    return signals

                text = resp.text[:5000]
                lang = source["language"]

                # Check if text contains disease-related terms in source language
                disease_terms = [t for t, l in DISEASE_TERMS_MULTILINGUAL.items() if l == lang]
                matches = [t for t in disease_terms if t in text]

                if not matches:
                    return signals

                # Translate a snippet of the content
                snippet = text[:800]
                translated = await self._translate_text(snippet, lang)

                signal = OutbreakSignal(
                    source=source["name"],
                    agent_name=self.name,
                    pathogen=None,
                    region="Unknown",
                    country="Unknown",
                    severity="watch",
                    confidence=0.50,
                    raw_text=translated[:500],
                    sources=[source["url"]],
                    metadata={
                        "original_language": lang,
                        "disease_terms_found": matches,
                        "source_name": source["name"],
                    },
                )
                signals.append(signal)

        except Exception as exc:
            self.log.debug("multilingual_source_error", source=source["name"], error=str(exc))

        return signals

    async def run(self) -> list[OutbreakSignal]:
        """Monitor multilingual health sources and return translated signals."""
        tasks = [self._fetch_multilingual_source(src) for src in HEALTH_SOURCES_MULTILINGUAL]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        signals: list[OutbreakSignal] = []
        for result in results:
            if isinstance(result, list):
                signals.extend(result)
            elif isinstance(result, Exception):
                self.log.debug("translation_task_error", error=str(result))

        self.log.info("translation_signals_found", count=len(signals))
        return signals
