"""
FastAPI middleware for HealthGuard Swarm.

- CORS middleware with configurable origins
- Optional API key authentication
- Request timing and structured logging
- Prometheus metrics integration
"""

from __future__ import annotations

import time
from typing import Callable

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from core.config import settings

logger = structlog.get_logger(__name__)


class RequestTimingMiddleware(BaseHTTPMiddleware):
    """Records request timing and logs each request with structured fields."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.monotonic()
        response = await call_next(request)
        elapsed = round((time.monotonic() - start) * 1000, 1)  # ms

        # Skip health check noise
        if request.url.path not in ("/health", "/metrics"):
            logger.info(
                "http_request",
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                duration_ms=elapsed,
                client_ip=request.client.host if request.client else "unknown",
            )

        response.headers["X-Process-Time-Ms"] = str(elapsed)
        return response


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Optional API key authentication middleware."""

    SKIP_PATHS = {"/health", "/status", "/docs", "/openapi.json", "/redoc", "/metrics"}

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip auth if no API key is configured
        if not settings.api_key:
            return await call_next(request)

        # Skip auth for public paths
        if request.url.path in self.SKIP_PATHS:
            return await call_next(request)

        provided_key = request.headers.get("X-API-Key") or request.query_params.get("api_key")
        if provided_key != settings.api_key:
            from fastapi.responses import JSONResponse
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
                headers={"WWW-Authenticate": "ApiKey"},
            )

        return await call_next(request)


def setup_middleware(app: FastAPI) -> None:
    """Attach all middleware to the FastAPI application."""
    cors_origins = [o.strip() for o in settings.cors_origins.split(",")]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestTimingMiddleware)
    app.add_middleware(APIKeyMiddleware)
