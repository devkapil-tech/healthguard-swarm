"""Outbreak endpoints — aggregated view across active events."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from agents.swarm_memory import swarm_memory
from core.models import VerifiedAlert

router = APIRouter(prefix="/outbreaks", tags=["outbreaks"])


@router.get("/")
async def list_outbreaks(
    region: Optional[str] = Query(None, description="Filter by WHO region"),
    pathogen: Optional[str] = Query(None, description="Filter by pathogen name"),
    limit: int = Query(20, ge=1, le=200),
) -> dict:
    """
    List active outbreak events with aggregated statistics.

    Returns outbreak events derived from active verified alerts.
    """
    alert_data_list = swarm_memory.list_alerts(active_only=True)
    outbreaks = []

    for data in alert_data_list:
        try:
            alert = VerifiedAlert.model_validate(data)

            if region and region.lower() not in alert.region.lower():
                continue
            if pathogen and alert.pathogen and pathogen.lower() not in alert.pathogen.lower():
                continue

            prediction = data.get("prediction", {})
            outbreak_entry = {
                "id": alert.id,
                "country": alert.country,
                "region": alert.region,
                "pathogen": alert.pathogen,
                "risk_level": alert.risk_level,
                "consensus_score": alert.consensus_score,
                "confirmed_by_agents": len(alert.confirmed_by),
                "signal_count": len(alert.signals),
                "recommendations": alert.recommendations[:3],
                "lat": alert.lat,
                "lon": alert.lon,
                "trajectory": prediction.get("trajectory", "unknown"),
                "r_number": prediction.get("r_number"),
                "affected_population": alert.affected_population,
                "first_detected": alert.timestamp.isoformat(),
                "last_updated": alert.last_updated.isoformat(),
            }
            outbreaks.append(outbreak_entry)
        except Exception:
            continue

    # Sort: critical first, then by signal count
    risk_order = {"critical": 4, "high": 3, "medium": 2, "low": 1}
    outbreaks.sort(
        key=lambda o: (risk_order.get(o["risk_level"], 0), o["signal_count"]),
        reverse=True,
    )

    return {
        "total": len(outbreaks),
        "outbreaks": outbreaks[:limit],
        "global_risk_matrix": swarm_memory.load_state("global_risk_matrix"),
    }


@router.get("/{outbreak_id}")
async def get_outbreak(outbreak_id: str) -> dict:
    """Get full details for a specific outbreak event."""
    # Outbreak IDs match alert IDs
    data = swarm_memory.load_alert(outbreak_id)
    if not data:
        raise HTTPException(status_code=404, detail=f"Outbreak '{outbreak_id}' not found")

    alert = VerifiedAlert.model_validate(data)
    prediction = data.get("prediction", {})

    # Aggregate signal sources
    sources = list({s.get("source", "") for s in data.get("signals", []) if s.get("source")})
    countries_mentioned = list({s.get("country", "") for s in data.get("signals", []) if s.get("country")})

    return {
        "id": alert.id,
        "country": alert.country,
        "region": alert.region,
        "pathogen": alert.pathogen,
        "risk_level": alert.risk_level,
        "consensus_score": alert.consensus_score,
        "confirmed_by_agents": alert.confirmed_by,
        "recommendations": alert.recommendations,
        "lat": alert.lat,
        "lon": alert.lon,
        "affected_population": alert.affected_population,
        "first_detected": alert.timestamp.isoformat(),
        "last_updated": alert.last_updated.isoformat(),
        "is_active": alert.is_active,
        "signal_count": len(alert.signals),
        "intelligence_sources": sources,
        "countries_mentioned": countries_mentioned,
        "prediction": prediction,
        "signals": [
            {
                "id": s.get("id"),
                "source": s.get("source"),
                "severity": s.get("severity"),
                "confidence": s.get("confidence"),
                "raw_text": s.get("raw_text", "")[:200],
                "timestamp": s.get("timestamp"),
            }
            for s in data.get("signals", [])[:20]
        ],
    }
