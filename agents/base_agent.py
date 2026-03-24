"""Abstract base class for all HealthGuard Swarm agents."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any, Optional

import structlog

from core.models import AgentFinding, OutbreakSignal

logger = structlog.get_logger(__name__)


class BaseAgent(ABC):
    """
    Abstract base class for all HealthGuard Swarm agents.

    Every agent must implement `run()` which returns a list of OutbreakSignals.
    The base class handles timing, error recovery, and structured logging.
    """

    name: str = "base_agent"
    category: str = "base"
    description: str = "Base agent"

    def __init__(self) -> None:
        self._run_count: int = 0
        self._error_count: int = 0
        self._last_run_ts: Optional[float] = None
        self._is_running: bool = False
        self.log = structlog.get_logger(self.__class__.__name__)

    @abstractmethod
    async def run(self) -> list[OutbreakSignal]:
        """
        Execute the agent's primary task.

        Returns:
            List of OutbreakSignal objects discovered in this run.
        """
        ...

    async def execute(self) -> AgentFinding:
        """
        Wrapper that runs the agent, handles errors, and packages results.

        Returns:
            AgentFinding containing all discovered signals.
        """
        if self._is_running:
            self.log.warning("agent_already_running", agent=self.name)
            return AgentFinding(agent_name=self.name, category=self.category)

        self._is_running = True
        start = time.monotonic()
        signals: list[OutbreakSignal] = []
        error_msg: Optional[str] = None

        try:
            self.log.info("agent_start", agent=self.name)
            signals = await self.run()
            self._run_count += 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._error_count += 1
            error_msg = str(exc)
            self.log.error("agent_error", agent=self.name, error=error_msg, exc_info=True)
        finally:
            elapsed = time.monotonic() - start
            self._last_run_ts = time.time()
            self._is_running = False
            self.log.info(
                "agent_complete",
                agent=self.name,
                signals_found=len(signals),
                elapsed_s=round(elapsed, 2),
                error=error_msg,
            )

        return AgentFinding(
            agent_name=self.name,
            category=self.category,
            signals=signals,
            summary=f"{self.name}: {len(signals)} signals found in {elapsed:.1f}s",
            metadata={"error": error_msg, "run_count": self._run_count},
        )

    @property
    def stats(self) -> dict[str, Any]:
        """Return agent runtime statistics."""
        return {
            "name": self.name,
            "category": self.category,
            "run_count": self._run_count,
            "error_count": self._error_count,
            "last_run_ts": self._last_run_ts,
            "is_running": self._is_running,
        }
