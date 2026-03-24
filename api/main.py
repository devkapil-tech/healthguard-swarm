"""
HealthGuard Swarm — FastAPI Application Entry Point.

Startup sequence:
  1. Mount hf-mount filesystems (models + data + workspace)
  2. Initialize swarm orchestrator (starts all 31 agent loops)
  3. Serve REST API + WebSocket streaming endpoint

Deployment targets:
  - HuggingFace Spaces (primary, port 7860)
  - Kubernetes (enterprise, port 7860)
  - Vercel (serverless, via vercel.json routing)
  - Local development: uvicorn api.main:app --reload
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from agents.orchestrator import orchestrator
from agents.swarm_memory import swarm_memory
from api.middleware import setup_middleware
from api.routes import alerts, analysis, health, outbreaks, predictions
from core.config import settings

logger = structlog.get_logger(__name__)


def _mount_hf_filesystem(repo_or_bucket: str, mount_point: str, mount_type: str = "repo") -> bool:
    """
    Attempt to mount a HuggingFace repo or bucket via hf-mount.

    Args:
        repo_or_bucket: HuggingFace repo ID or bucket name.
        mount_point: Local filesystem path to mount at.
        mount_type: "repo" for model repos, "bucket" for HF Buckets.

    Returns:
        True if mount succeeded or was already mounted.
    """
    import pathlib
    mp = pathlib.Path(mount_point)

    # Check if already mounted
    if mp.exists() and any(mp.iterdir()):
        logger.info("hf_mount_already_active", path=mount_point)
        return True

    mp.mkdir(parents=True, exist_ok=True)

    try:
        result = subprocess.run(
            ["hf-mount", "start", mount_type, repo_or_bucket, mount_point],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            logger.info("hf_mount_success", repo=repo_or_bucket, path=mount_point)
            return True
        else:
            logger.warning(
                "hf_mount_failed",
                repo=repo_or_bucket,
                stderr=result.stderr[:200],
            )
            return False
    except FileNotFoundError:
        logger.warning("hf_mount_not_installed", hint="Install: curl -fsSL https://raw.githubusercontent.com/huggingface/hf-mount/main/install.sh | sh")
        return False
    except subprocess.TimeoutExpired:
        logger.warning("hf_mount_timeout", repo=repo_or_bucket)
        return False
    except Exception as exc:
        logger.warning("hf_mount_error", error=str(exc))
        return False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI lifespan context manager.

    On startup:
      - Mount hf-mount filesystems (graceful fallback if unavailable)
      - Start swarm orchestrator
    On shutdown:
      - Stop swarm orchestrator
      - Close alert router connections
    """
    logger.info("healthguard_swarm_starting", version=settings.app_version)

    # Mount hf-mount filesystems (best-effort; fallback to tmp if unavailable)
    mounts = [
        (settings.jepa_model_id, str(settings.hf_models_mount / "ijepa"), "repo"),
        (settings.reasoning_model_id, str(settings.hf_models_mount / "reasoning"), "repo"),
        (settings.hf_dataset_id, str(settings.hf_data_mount), "bucket"),
        (settings.hf_dataset_id, str(settings.hf_workspace_mount), "bucket"),
    ]

    mount_results = {}
    for repo, path, mtype in mounts:
        mount_results[path] = _mount_hf_filesystem(repo, path, mtype)

    logger.info("hf_mounts_complete", results=mount_results)

    # Start swarm orchestrator (non-blocking background tasks)
    await orchestrator.start()
    logger.info("swarm_orchestrator_started")

    yield

    # Shutdown
    logger.info("healthguard_swarm_shutting_down")
    await orchestrator.stop()

    from core.alerts import alert_router
    await alert_router.close()

    logger.info("healthguard_swarm_stopped")


# ------------------------------------------------------------------
# Application instance
# ------------------------------------------------------------------
app = FastAPI(
    title="HealthGuard Swarm",
    description=(
        "AI-powered global health intelligence and outbreak early-warning system. "
        "31 specialized agents monitor WHO, GDELT, social media, satellite imagery, "
        "and genomic databases 24/7. Powered by JEPA ViT-H and DeepSeek-R1 via hf-mount."
    ),
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# Register middleware
setup_middleware(app)

# Register route modules
app.include_router(health.router)
app.include_router(alerts.router)
app.include_router(outbreaks.router)
app.include_router(predictions.router)
app.include_router(analysis.router)


# ------------------------------------------------------------------
# WebSocket: Real-time alert streaming
# ------------------------------------------------------------------
class ConnectionManager:
    """Manages WebSocket connections for real-time alert streaming."""

    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info("ws_connected", total=len(self.active_connections))

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict) -> None:
        dead = []
        for ws in self.active_connections:
            try:
                await ws.send_text(json.dumps(message, default=str))
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


ws_manager = ConnectionManager()


@app.websocket("/ws/alerts")
async def websocket_alert_stream(websocket: WebSocket) -> None:
    """
    WebSocket endpoint for real-time alert streaming.

    Clients receive a JSON message every time a new alert is verified
    or updated. Also sends the full current alert list on connect.
    """
    await ws_manager.connect(websocket)

    # Send current alerts on connect
    try:
        current_alerts = swarm_memory.list_alerts(active_only=True)
        await websocket.send_text(json.dumps({
            "type": "initial_state",
            "alerts": current_alerts,
            "timestamp": datetime.utcnow().isoformat(),
        }, default=str))

        last_alert_count = len(current_alerts)

        while True:
            await asyncio.sleep(10)  # Poll every 10 seconds
            alerts = swarm_memory.list_alerts(active_only=True)
            current_count = len(alerts)

            if current_count != last_alert_count:
                await websocket.send_text(json.dumps({
                    "type": "alerts_update",
                    "alerts": alerts,
                    "new_count": current_count - last_alert_count,
                    "timestamp": datetime.utcnow().isoformat(),
                }, default=str))
                last_alert_count = current_count

            # Send heartbeat
            await websocket.send_text(json.dumps({
                "type": "heartbeat",
                "timestamp": datetime.utcnow().isoformat(),
                "active_alerts": current_count,
            }))

    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
        logger.info("ws_disconnected", remaining=len(ws_manager.active_connections))


# ------------------------------------------------------------------
# Root endpoint
# ------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root() -> HTMLResponse:
    """Landing page with links to API documentation."""
    html = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>HealthGuard Swarm</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
           max-width: 800px; margin: 60px auto; padding: 0 20px;
           background: #0f1117; color: #e2e8f0; }
    h1 { color: #68d391; font-size: 2.5rem; margin-bottom: 0.5rem; }
    p { color: #a0aec0; line-height: 1.6; }
    .badge { display: inline-block; background: #2d3748; border-radius: 4px;
             padding: 2px 8px; font-size: 0.85rem; margin: 2px; color: #68d391; }
    .links a { display: inline-block; margin: 8px 8px 8px 0;
               background: #2d6a4f; color: #fff; padding: 10px 20px;
               border-radius: 6px; text-decoration: none; font-weight: 600; }
    .links a:hover { background: #40916c; }
    .status { background: #1a202c; border: 1px solid #2d3748; border-radius: 8px;
              padding: 16px; margin: 20px 0; }
  </style>
</head>
<body>
  <h1>HealthGuard Swarm</h1>
  <p>AI-powered global health intelligence &amp; outbreak early-warning system.</p>
  <p>
    <span class="badge">31 Agents</span>
    <span class="badge">JEPA ViT-H</span>
    <span class="badge">DeepSeek-R1</span>
    <span class="badge">hf-mount</span>
    <span class="badge">WHO / GDELT / CDC</span>
  </p>
  <div class="status">
    <strong>Status:</strong> Running &bull;
    <strong>API:</strong> v1.0 &bull;
    <strong>Workspace:</strong> hf-mount or local fallback
  </div>
  <div class="links">
    <a href="/docs">API Docs (Swagger)</a>
    <a href="/redoc">ReDoc</a>
    <a href="/alerts/">Alerts</a>
    <a href="/outbreaks/">Outbreaks</a>
    <a href="/status">Status</a>
  </div>
  <p style="margin-top:40px; font-size:0.85rem; color:#4a5568;">
    Open source &bull;
    <a href="https://github.com/devkapil-tech/healthguard-swarm" style="color:#68d391;">
      GitHub
    </a>
    &bull; Apache 2.0
  </p>
</body>
</html>
"""
    return HTMLResponse(content=html)


# ------------------------------------------------------------------
# Prometheus metrics (optional)
# ------------------------------------------------------------------
if settings.prometheus_enabled:
    try:
        from prometheus_client import make_asgi_app, Counter, Histogram

        signals_counter = Counter(
            "healthguard_signals_total",
            "Total outbreak signals detected",
            ["source", "severity"],
        )
        request_latency = Histogram(
            "healthguard_request_duration_seconds",
            "HTTP request latency",
            ["method", "endpoint"],
        )

        metrics_app = make_asgi_app()
        app.mount("/metrics", metrics_app)
    except ImportError:
        logger.warning("prometheus_client_not_installed_skipping_metrics")
