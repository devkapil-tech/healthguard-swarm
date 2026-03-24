"""Health check and system status endpoints."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter

from agents.orchestrator import orchestrator
from agents.swarm_memory import swarm_memory
from core.config import settings
from core.models import SwarmStatus
from ml.model_loader import model_loader

router = APIRouter(tags=["system"])


@router.get("/health")
async def health_check() -> dict:
    """Basic health check — returns 200 if the service is running."""
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "timestamp": datetime.utcnow().isoformat(),
    }


@router.get("/status", response_model=SwarmStatus)
async def swarm_status() -> SwarmStatus:
    """Detailed swarm status including agent activity and hf-mount health."""
    return orchestrator.status


@router.get("/status/mounts")
async def mount_status() -> dict:
    """Return hf-mount filesystem status for all model and data mounts."""
    return {
        "models_mount": settings.hf_models_mount.exists(),
        "data_mount": settings.hf_data_mount.exists(),
        "workspace_mount": settings.hf_workspace_mount.exists(),
        "workspace_is_hf_mount": swarm_memory.is_hf_mounted(),
        "model_cache": model_loader.get_mount_status(),
        "checked_at": datetime.utcnow().isoformat(),
    }


@router.get("/status/sitrep")
async def latest_sitrep() -> dict:
    """Return the latest auto-generated situation report."""
    sitrep = swarm_memory.load_state("latest_sitrep")
    return {
        "sitrep": sitrep or "No situation report available yet.",
        "generated_at": datetime.utcnow().isoformat(),
    }
