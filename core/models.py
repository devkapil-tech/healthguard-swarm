"""Pydantic data models for HealthGuard Swarm."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class OutbreakSignal(BaseModel):
    """A raw outbreak signal detected by an ingestion or analysis agent."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source: str
    agent_name: str = ""
    pathogen: Optional[str] = None
    region: str
    country: str
    lat: Optional[float] = None
    lon: Optional[float] = None
    severity: Literal["watch", "warning", "critical"] = "watch"
    confidence: float = Field(ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    raw_text: str = ""
    sources: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("confidence")
    @classmethod
    def clamp_confidence(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


class VerifiedAlert(BaseModel):
    """A consensus-verified outbreak alert produced by the verification layer."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    signals: list[OutbreakSignal] = Field(default_factory=list)
    consensus_score: float = Field(ge=0.0, le=1.0)
    confirmed_by: list[str] = Field(default_factory=list)
    risk_level: Literal["low", "medium", "high", "critical"] = "low"
    affected_population: Optional[int] = None
    recommendations: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    pathogen: Optional[str] = None
    region: str = ""
    country: str = ""
    lat: Optional[float] = None
    lon: Optional[float] = None
    is_active: bool = True
    last_updated: datetime = Field(default_factory=datetime.utcnow)


class AgentFinding(BaseModel):
    """A structured finding published by an agent to swarm memory."""

    finding_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_name: str
    category: Literal["ingestion", "analysis", "intelligence", "reporting"]
    signals: list[OutbreakSignal] = Field(default_factory=list)
    summary: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ImageAnalysisRequest(BaseModel):
    """Request payload for image analysis endpoint."""

    image_url: Optional[str] = None
    image_base64: Optional[str] = None
    region: str = ""
    analysis_type: Literal["medical", "satellite", "general"] = "general"
    context: str = ""


class ImageAnalysisResult(BaseModel):
    """Result from JEPA image analysis."""

    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    anomalies_detected: bool = False
    anomaly_score: float = 0.0
    features: list[str] = Field(default_factory=list)
    description: str = ""
    confidence: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class TextAnalysisRequest(BaseModel):
    """Request for DeepSeek-powered text reasoning."""

    text: str
    context: str = ""
    language: str = "en"
    task: Literal["classify", "extract_signals", "summarize", "risk_assess"] = "classify"


class TextAnalysisResult(BaseModel):
    """Result from DeepSeek-R1 text reasoning."""

    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task: str
    result: str
    signals: list[OutbreakSignal] = Field(default_factory=list)
    confidence: float = 0.0
    reasoning: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class SwarmStatus(BaseModel):
    """Current status of the swarm orchestrator."""

    running: bool
    active_agents: list[str]
    total_signals_today: int
    total_alerts_today: int
    last_ingestion_run: Optional[datetime]
    last_analysis_run: Optional[datetime]
    last_verification_run: Optional[datetime]
    hf_mount_status: dict[str, bool]
    uptime_seconds: float


class PredictionResult(BaseModel):
    """Outbreak trajectory prediction."""

    prediction_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    alert_id: str
    trajectory: Literal["declining", "stable", "growing", "exponential"]
    r_number: Optional[float] = None  # Effective reproduction number
    peak_estimate_days: Optional[int] = None
    affected_countries_forecast: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    model_used: str = ""
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class AlertVerificationRequest(BaseModel):
    """Request to manually verify or dispute an alert."""

    alert_id: str
    action: Literal["confirm", "dispute", "escalate", "resolve"]
    notes: str = ""
    verified_by: str = ""
