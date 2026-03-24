"""
Swarm Shared Memory via hf-mount filesystem.

All agents write findings to /mnt/healthguard-swarm-workspace (HuggingFace Bucket
mounted via hf-mount). When hf-mount is unavailable, a local tmp directory is used
as a transparent fallback so local development works without credentials.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import structlog

from core.config import settings

logger = structlog.get_logger(__name__)

# Primary workspace on hf-mount, fallback to tmp
AGENT_WORKSPACE = Path(os.environ.get("HF_WORKSPACE_MOUNT", str(settings.hf_workspace_mount)))
_FALLBACK_DIR: Optional[Path] = None


def _workspace() -> Path:
    """Return the active workspace path, creating it if needed."""
    global _FALLBACK_DIR

    if AGENT_WORKSPACE.exists():
        return AGENT_WORKSPACE

    # hf-mount not available — use local fallback
    if _FALLBACK_DIR is None:
        _FALLBACK_DIR = Path(tempfile.mkdtemp(prefix="healthguard_swarm_"))
        logger.warning(
            "hf_mount_unavailable",
            fallback=str(_FALLBACK_DIR),
            msg="Using local tmp dir — data will not persist across container restarts.",
        )
    return _FALLBACK_DIR


class SwarmSharedMemory:
    """
    Shared filesystem-based memory for inter-agent coordination.

    Layout:
        {workspace}/
          findings/          <- per-agent JSON findings files
          alerts/            <- verified alert records
          consensus/         <- per-outbreak consensus tracking
          state/             <- orchestrator state
    """

    def __init__(self) -> None:
        self._ws: Optional[Path] = None

    @property
    def workspace(self) -> Path:
        if self._ws is None:
            ws = _workspace()
            for subdir in ("findings", "alerts", "consensus", "state"):
                (ws / subdir).mkdir(parents=True, exist_ok=True)
            self._ws = ws
        return self._ws

    # ------------------------------------------------------------------
    # Agent findings
    # ------------------------------------------------------------------

    def publish_finding(self, agent_name: str, finding: dict[str, Any]) -> str:
        """
        Persist an agent finding to the shared workspace.

        Args:
            agent_name: Unique agent identifier string.
            finding: Serializable dict (typically from AgentFinding.model_dump()).

        Returns:
            Path of the written file as a string.
        """
        finding_id = str(uuid.uuid4())
        filename = f"{agent_name}_{int(time.time())}_{finding_id[:8]}.json"
        path = self.workspace / "findings" / filename

        record = {
            "finding_id": finding_id,
            "agent_name": agent_name,
            "published_at": datetime.utcnow().isoformat(),
            **finding,
        }

        path.write_text(json.dumps(record, indent=2, default=str))
        logger.debug("finding_published", agent=agent_name, path=str(path))
        return str(path)

    def read_all_findings(self, since_minutes: int = 15) -> list[dict[str, Any]]:
        """
        Read all agent findings published within the last N minutes.

        Args:
            since_minutes: Look-back window in minutes.

        Returns:
            List of finding dicts sorted by publication time (newest last).
        """
        cutoff = time.time() - (since_minutes * 60)
        findings: list[dict[str, Any]] = []
        findings_dir = self.workspace / "findings"

        for p in sorted(findings_dir.glob("*.json")):
            if p.stat().st_mtime < cutoff:
                continue
            try:
                data = json.loads(p.read_text())
                findings.append(data)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("finding_read_error", path=str(p), error=str(exc))

        return findings

    # ------------------------------------------------------------------
    # Consensus tracking
    # ------------------------------------------------------------------

    def record_signal(self, outbreak_id: str, agent_name: str, signal_data: dict[str, Any]) -> None:
        """Record that an agent has detected a signal for a specific outbreak."""
        consensus_path = self.workspace / "consensus" / f"{outbreak_id}.json"

        if consensus_path.exists():
            record = json.loads(consensus_path.read_text())
        else:
            record = {
                "outbreak_id": outbreak_id,
                "first_seen": datetime.utcnow().isoformat(),
                "agent_confirmations": {},
                "signal_count": 0,
            }

        record["agent_confirmations"][agent_name] = {
            "confirmed_at": datetime.utcnow().isoformat(),
            "signal": signal_data,
        }
        record["signal_count"] = len(record["agent_confirmations"])
        record["last_updated"] = datetime.utcnow().isoformat()

        consensus_path.write_text(json.dumps(record, indent=2, default=str))

    def check_for_consensus(self, outbreak_id: str) -> dict[str, Any]:
        """
        Check consensus status for an outbreak.

        Returns:
            Dict with keys: outbreak_id, agent_count, has_consensus, confirming_agents.
        """
        consensus_path = self.workspace / "consensus" / f"{outbreak_id}.json"

        if not consensus_path.exists():
            return {
                "outbreak_id": outbreak_id,
                "agent_count": 0,
                "has_consensus": False,
                "confirming_agents": [],
            }

        record = json.loads(consensus_path.read_text())
        confirming_agents = list(record.get("agent_confirmations", {}).keys())
        agent_count = len(confirming_agents)

        return {
            "outbreak_id": outbreak_id,
            "agent_count": agent_count,
            "has_consensus": agent_count >= settings.consensus_threshold,
            "confirming_agents": confirming_agents,
            "first_seen": record.get("first_seen"),
        }

    def get_all_consensus_records(self, min_agents: int = 1) -> list[dict[str, Any]]:
        """Return all outbreak records with at least min_agents confirmations."""
        results = []
        consensus_dir = self.workspace / "consensus"
        for p in consensus_dir.glob("*.json"):
            try:
                record = json.loads(p.read_text())
                if len(record.get("agent_confirmations", {})) >= min_agents:
                    results.append(record)
            except (json.JSONDecodeError, OSError):
                continue
        return results

    # ------------------------------------------------------------------
    # Alert persistence
    # ------------------------------------------------------------------

    def save_alert(self, alert_id: str, alert_data: dict[str, Any]) -> None:
        """Persist a verified alert to the shared workspace."""
        path = self.workspace / "alerts" / f"{alert_id}.json"
        alert_data["saved_at"] = datetime.utcnow().isoformat()
        path.write_text(json.dumps(alert_data, indent=2, default=str))

    def load_alert(self, alert_id: str) -> Optional[dict[str, Any]]:
        """Load a specific alert by ID."""
        path = self.workspace / "alerts" / f"{alert_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    def list_alerts(self, active_only: bool = True) -> list[dict[str, Any]]:
        """List all stored alerts."""
        alerts = []
        alerts_dir = self.workspace / "alerts"
        for p in sorted(alerts_dir.glob("*.json"), reverse=True):
            try:
                data = json.loads(p.read_text())
                if active_only and not data.get("is_active", True):
                    continue
                alerts.append(data)
            except (json.JSONDecodeError, OSError):
                continue
        return alerts

    # ------------------------------------------------------------------
    # Orchestrator state
    # ------------------------------------------------------------------

    def save_state(self, key: str, value: Any) -> None:
        """Persist orchestrator state."""
        path = self.workspace / "state" / f"{key}.json"
        path.write_text(json.dumps({"key": key, "value": value, "ts": time.time()}, default=str))

    def load_state(self, key: str) -> Optional[Any]:
        """Load orchestrator state."""
        path = self.workspace / "state" / f"{key}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text()).get("value")
        except (json.JSONDecodeError, OSError):
            return None

    def is_hf_mounted(self) -> bool:
        """Return True if the hf-mount workspace is actually mounted."""
        return AGENT_WORKSPACE.exists()


# Module-level singleton used by all agents
swarm_memory = SwarmSharedMemory()
