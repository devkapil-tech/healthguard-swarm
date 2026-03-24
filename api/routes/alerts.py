"""Alert endpoints for HealthGuard Swarm."""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query

from agents.swarm_memory import swarm_memory
from core.models import AlertVerificationRequest, VerifiedAlert

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("/", response_model=list[VerifiedAlert])
async def list_alerts(
    active_only: bool = Query(True, description="Return only active alerts"),
    risk_level: Optional[Literal["low", "medium", "high", "critical"]] = Query(
        None, description="Filter by minimum risk level"
    ),
    country: Optional[str] = Query(None, description="Filter by country name"),
    limit: int = Query(50, ge=1, le=500),
) -> list[VerifiedAlert]:
    """
    List all verified outbreak alerts.

    Returns alerts sorted by timestamp (newest first).
    """
    alert_data_list = swarm_memory.list_alerts(active_only=active_only)
    alerts = []

    risk_order = {"critical": 4, "high": 3, "medium": 2, "low": 1}
    min_risk_score = risk_order.get(risk_level, 0) if risk_level else 0

    for data in alert_data_list:
        try:
            alert = VerifiedAlert.model_validate(data)
            if min_risk_score and risk_order.get(alert.risk_level, 0) < min_risk_score:
                continue
            if country and country.lower() not in alert.country.lower():
                continue
            alerts.append(alert)
        except Exception:
            continue

    # Sort by timestamp descending
    alerts.sort(key=lambda a: a.timestamp, reverse=True)
    return alerts[:limit]


@router.get("/{alert_id}", response_model=VerifiedAlert)
async def get_alert(alert_id: str) -> VerifiedAlert:
    """Get a specific alert by ID."""
    data = swarm_memory.load_alert(alert_id)
    if not data:
        raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found")
    return VerifiedAlert.model_validate(data)


@router.post("/verify")
async def verify_alert(request: AlertVerificationRequest) -> dict:
    """
    Manually verify, dispute, escalate, or resolve an alert.

    Actions:
    - confirm: Mark alert as human-verified
    - dispute: Flag alert for review (does not deactivate)
    - escalate: Raise risk level to 'critical'
    - resolve: Mark alert as resolved (deactivates)
    """
    data = swarm_memory.load_alert(request.alert_id)
    if not data:
        raise HTTPException(status_code=404, detail=f"Alert '{request.alert_id}' not found")

    action = request.action
    if action == "confirm":
        data["human_verified"] = True
        data["verified_by"] = request.verified_by
        data["verification_notes"] = request.notes
    elif action == "dispute":
        data["disputed"] = True
        data["dispute_notes"] = request.notes
    elif action == "escalate":
        data["risk_level"] = "critical"
        data["escalated_by"] = request.verified_by
        data["escalation_notes"] = request.notes
    elif action == "resolve":
        data["is_active"] = False
        data["resolved_by"] = request.verified_by
        data["resolution_notes"] = request.notes

    swarm_memory.save_alert(request.alert_id, data)
    return {"status": "updated", "alert_id": request.alert_id, "action": action}
