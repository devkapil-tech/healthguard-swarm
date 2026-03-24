"""
HuggingFace dataset agent via hf-mount filesystem.

Reads from the global-health-intelligence dataset mounted at
/mnt/healthguard-data via hf-mount. Falls back to downloading
via huggingface_hub when the mount is unavailable.

Dataset structure (on hf-mount):
    /mnt/healthguard-data/
        outbreaks/          <- historical outbreak records (JSON/Parquet)
        signals/            <- raw signal archive
        satellite/          <- satellite imagery paths
        mobility/           <- mobility anomaly records
        genomics/           <- sequence metadata
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import structlog

from core.config import settings

logger = structlog.get_logger(__name__)

DATA_ROOT = Path(os.environ.get("HF_DATA_MOUNT", str(settings.hf_data_mount)))


class DatasetAgent:
    """
    Reads and writes health intelligence data via hf-mount filesystem.

    Acts as a data access layer between agents and the hf-mount
    HuggingFace Bucket filesystem.
    """

    def __init__(self) -> None:
        self._initialized = False
        self._local_fallback = False

    def _ensure_dirs(self) -> None:
        """Create required subdirectory structure if not exists."""
        for subdir in ("outbreaks", "signals", "satellite", "mobility", "genomics"):
            (DATA_ROOT / subdir).mkdir(parents=True, exist_ok=True)
        self._initialized = True

    def is_mounted(self) -> bool:
        """Return True if hf-mount data directory is available."""
        return DATA_ROOT.exists()

    def load_historical_outbreaks(
        self, limit: int = 100, region: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """Load historical outbreak records from the dataset."""
        outbreaks_dir = DATA_ROOT / "outbreaks"
        if not outbreaks_dir.exists():
            return []

        records = []
        for json_file in sorted(outbreaks_dir.glob("*.json"), reverse=True)[:limit]:
            try:
                data = json.loads(json_file.read_text())
                if region and data.get("region", "").lower() != region.lower():
                    continue
                records.append(data)
            except Exception:
                continue

        return records

    def save_signal_archive(
        self, source: str, signals: list[dict[str, Any]]
    ) -> str:
        """Archive processed signals to the dataset."""
        self._ensure_dirs()
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        safe_source = source.lower().replace(" ", "_").replace("/", "_")
        filename = f"{safe_source}_{timestamp}.json"
        path = DATA_ROOT / "signals" / filename

        path.write_text(json.dumps({
            "source": source,
            "archived_at": timestamp,
            "signal_count": len(signals),
            "signals": signals,
        }, indent=2, default=str))

        logger.info("signals_archived", source=source, count=len(signals), path=str(path))
        return str(path)

    def load_mobility_anomalies(self) -> list[dict[str, Any]]:
        """Load cached mobility anomaly records."""
        mobility_dir = DATA_ROOT / "mobility"
        if not mobility_dir.exists():
            return []

        anomalies = []
        for json_file in mobility_dir.glob("*.json"):
            try:
                data = json.loads(json_file.read_text())
                if isinstance(data, list):
                    anomalies.extend(data)
                else:
                    anomalies.append(data)
            except Exception:
                continue
        return anomalies

    def list_satellite_imagery(self, region: Optional[str] = None) -> list[str]:
        """Return paths to available satellite imagery files."""
        satellite_dir = DATA_ROOT / "satellite"
        if not satellite_dir.exists():
            return []

        paths = []
        for ext in ("*.tif", "*.tiff", "*.jp2", "*.png"):
            for p in satellite_dir.rglob(ext):
                if region and region.lower() not in p.stem.lower():
                    continue
                paths.append(str(p))
        return paths

    def get_dataset_stats(self) -> dict[str, Any]:
        """Return statistics about the available dataset."""
        stats: dict[str, Any] = {
            "mounted": self.is_mounted(),
            "data_root": str(DATA_ROOT),
        }

        if not self.is_mounted():
            return stats

        for subdir in ("outbreaks", "signals", "satellite", "mobility", "genomics"):
            subpath = DATA_ROOT / subdir
            if subpath.exists():
                files = list(subpath.rglob("*"))
                stats[subdir] = {
                    "file_count": sum(1 for f in files if f.is_file()),
                    "total_size_kb": round(sum(f.stat().st_size for f in files if f.is_file()) / 1024, 1),
                }
            else:
                stats[subdir] = {"file_count": 0, "total_size_kb": 0}

        return stats


# Module-level singleton
dataset_agent = DatasetAgent()
