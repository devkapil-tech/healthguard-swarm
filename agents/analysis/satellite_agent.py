"""
Satellite imagery anomaly detection agent.

Uses JEPA ViT-H model (lazy-loaded via hf-mount) to analyze Sentinel-2
imagery for anomaly patterns associated with disease outbreaks:
unusual burial activity, field hospital construction, quarantine zones.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Optional

import structlog

from agents.base_agent import BaseAgent
from core.config import settings
from core.models import OutbreakSignal

logger = structlog.get_logger(__name__)

IMAGERY_CATALOG_PATH = Path(os.environ.get("HF_DATA_MOUNT", str(settings.hf_data_mount))) / "satellite"

# Anomaly score thresholds
CRITICAL_ANOMALY_THRESHOLD = 0.80
WARNING_ANOMALY_THRESHOLD = 0.55


class SatelliteAgent(BaseAgent):
    """Analyzes satellite imagery for health-related anomalies using JEPA."""

    name = "satellite_agent"
    category = "analysis"
    description = "Sentinel-2 imagery anomaly detection via JEPA ViT-H"

    def __init__(self) -> None:
        super().__init__()
        self._jepa_analyzer: Optional[Any] = None

    async def _get_analyzer(self) -> Any:
        """Lazy-load JEPA analyzer on first use."""
        if self._jepa_analyzer is None:
            try:
                from ml.jepa_analyzer import JEPAAnalyzer
                self._jepa_analyzer = JEPAAnalyzer()
                await self._jepa_analyzer.initialize()
                self.log.info("jepa_analyzer_loaded")
            except Exception as exc:
                self.log.error("jepa_load_failed", error=str(exc))
                self._jepa_analyzer = None
        return self._jepa_analyzer

    def _find_imagery_files(self) -> list[Path]:
        """Discover imagery files from hf-mount or local fallback."""
        paths: list[Path] = []
        if IMAGERY_CATALOG_PATH.exists():
            for ext in ("*.tif", "*.tiff", "*.jpg", "*.png"):
                paths.extend(IMAGERY_CATALOG_PATH.rglob(ext))
        return paths[:50]  # Process up to 50 images per run

    def _anomaly_to_signal(
        self,
        image_path: Path,
        anomaly_score: float,
        features: list[str],
        region_meta: dict[str, Any],
    ) -> Optional[OutbreakSignal]:
        """Convert anomaly detection result into an OutbreakSignal."""
        if anomaly_score < WARNING_ANOMALY_THRESHOLD:
            return None

        severity = "critical" if anomaly_score >= CRITICAL_ANOMALY_THRESHOLD else "warning"
        description = ", ".join(features) if features else "Unspecified anomaly"

        return OutbreakSignal(
            source="Sentinel-2 Satellite Imagery",
            agent_name=self.name,
            pathogen=None,
            region=region_meta.get("region", "Unknown"),
            country=region_meta.get("country", "Unknown"),
            lat=region_meta.get("lat"),
            lon=region_meta.get("lon"),
            severity=severity,
            confidence=min(anomaly_score, 0.95),
            raw_text=f"Satellite anomaly detected: {description}. Image: {image_path.name}",
            sources=[str(image_path)],
            metadata={
                "anomaly_score": anomaly_score,
                "features_detected": features,
                "image_path": str(image_path),
            },
        )

    async def _analyze_single_image(
        self,
        analyzer: Any,
        image_path: Path,
    ) -> tuple[float, list[str], dict[str, Any]]:
        """Run JEPA analysis on a single image file."""
        region_meta = self._parse_region_from_path(image_path)
        try:
            result = await asyncio.get_event_loop().run_in_executor(
                None, analyzer.analyze_file, str(image_path)
            )
            return (
                result.get("anomaly_score", 0.0),
                result.get("features", []),
                region_meta,
            )
        except Exception as exc:
            self.log.warning("image_analysis_failed", path=str(image_path), error=str(exc))
            return 0.0, [], region_meta

    def _parse_region_from_path(self, image_path: Path) -> dict[str, Any]:
        """
        Extract region metadata from standardized file path structure.

        Expected format: {country}_{region}_{lat}_{lon}_{date}.tif
        """
        parts = image_path.stem.split("_")
        meta: dict[str, Any] = {"country": "Unknown", "region": "Unknown"}
        if len(parts) >= 2:
            meta["country"] = parts[0].replace("-", " ").title()
            meta["region"] = parts[1].replace("-", " ").title()
        if len(parts) >= 4:
            try:
                meta["lat"] = float(parts[2])
                meta["lon"] = float(parts[3])
            except ValueError:
                pass
        return meta

    async def run(self) -> list[OutbreakSignal]:
        """Scan satellite imagery catalog and return anomaly signals."""
        signals: list[OutbreakSignal] = []

        image_files = self._find_imagery_files()
        if not image_files:
            self.log.info("satellite_no_imagery", catalog=str(IMAGERY_CATALOG_PATH))
            # Return a synthetic demo signal in development mode
            if os.environ.get("HEALTHGUARD_DEV_MODE"):
                signals.append(OutbreakSignal(
                    source="Sentinel-2 Demo",
                    agent_name=self.name,
                    region="West Africa",
                    country="Guinea",
                    lat=9.9456,
                    lon=-11.1874,
                    severity="watch",
                    confidence=0.40,
                    raw_text="[DEV] Satellite imagery catalog not mounted — no real analysis performed.",
                ))
            return signals

        analyzer = await self._get_analyzer()
        if analyzer is None:
            self.log.warning("satellite_skipping_no_model")
            return signals

        # Analyze images concurrently (up to 5 at a time)
        semaphore = asyncio.Semaphore(5)

        async def analyze_with_semaphore(img_path: Path) -> Optional[OutbreakSignal]:
            async with semaphore:
                score, features, region = await self._analyze_single_image(analyzer, img_path)
                return self._anomaly_to_signal(img_path, score, features, region)

        results = await asyncio.gather(*[analyze_with_semaphore(p) for p in image_files])
        signals = [s for s in results if s is not None]
        self.log.info("satellite_signals_found", count=len(signals), images_processed=len(image_files))
        return signals
