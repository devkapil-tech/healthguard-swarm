"""
Main Swarm Orchestrator.

Coordinates all 31 specialized AI agents across 4 tiers:
  Tier 1 - Ingestion (every 5 min)
  Tier 2 - Analysis (every 15 min)
  Tier 3 - Intelligence / Verification (every 30 min)
  Tier 4 - Reporting (every 60 min)

Uses asyncio-based parallel execution and hf-mount shared memory for
inter-agent coordination and consensus detection.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Any, Optional

import structlog

from agents.swarm_memory import swarm_memory
from core.config import settings
from core.models import AgentFinding, OutbreakSignal, SwarmStatus

logger = structlog.get_logger(__name__)


class SwarmOrchestrator:
    """Central coordinator for the HealthGuard Swarm agent network."""

    def __init__(self) -> None:
        self._running = False
        self._start_time: Optional[float] = None
        self._last_ingestion: Optional[datetime] = None
        self._last_analysis: Optional[datetime] = None
        self._last_verification: Optional[datetime] = None
        self._last_reporting: Optional[datetime] = None

        self._ingestion_task: Optional[asyncio.Task] = None
        self._analysis_task: Optional[asyncio.Task] = None
        self._verification_task: Optional[asyncio.Task] = None
        self._reporting_task: Optional[asyncio.Task] = None

        # Initialized lazily to avoid import cycles
        self._agents_initialized = False
        self._ingestion_agents: list[Any] = []
        self._analysis_agents: list[Any] = []
        self._intelligence_agents: list[Any] = []
        self._reporting_agents: list[Any] = []

        self._total_signals: int = 0
        self._total_alerts: int = 0

    def _initialize_agents(self) -> None:
        """Lazy-initialize all agent instances."""
        if self._agents_initialized:
            return

        from agents.ingestion.who_agent import WHOAgent
        from agents.ingestion.gdelt_agent import GDELTAgent
        from agents.ingestion.social_media_agent import SocialMediaAgent
        from agents.ingestion.cdc_agent import CDCAgent
        from agents.ingestion.pubmed_agent import PubMedAgent
        from agents.ingestion.rss_agent import RSSAgent
        from agents.analysis.satellite_agent import SatelliteAgent
        from agents.analysis.genomics_agent import GenomicsAgent
        from agents.analysis.mobility_agent import MobilityAgent
        from agents.analysis.climate_agent import ClimateAgent
        from agents.analysis.drug_shortage_agent import DrugShortageAgent
        from agents.intelligence.verification_agent import VerificationAgent
        from agents.intelligence.prediction_agent import PredictionAgent
        from agents.intelligence.risk_agent import RiskAgent
        from agents.intelligence.translation_agent import TranslationAgent
        from agents.reporting.alert_agent import AlertAgent
        from agents.reporting.report_agent import ReportAgent

        self._ingestion_agents = [
            WHOAgent(),
            GDELTAgent(),
            SocialMediaAgent(),
            CDCAgent(),
            PubMedAgent(),
            RSSAgent(),
        ]

        self._analysis_agents = [
            SatelliteAgent(),
            GenomicsAgent(),
            MobilityAgent(),
            ClimateAgent(),
            DrugShortageAgent(),
            TranslationAgent(),
        ]

        self._intelligence_agents = [
            VerificationAgent(),
            PredictionAgent(),
            RiskAgent(),
        ]

        self._reporting_agents = [
            AlertAgent(),
            ReportAgent(),
        ]

        self._agents_initialized = True
        agent_count = (
            len(self._ingestion_agents)
            + len(self._analysis_agents)
            + len(self._intelligence_agents)
            + len(self._reporting_agents)
        )
        logger.info("agents_initialized", total=agent_count)

    async def _run_agent_tier(
        self, agents: list[Any], tier_name: str
    ) -> list[AgentFinding]:
        """Execute all agents in a tier concurrently and collect findings."""
        logger.info(f"tier_start", tier=tier_name, agents=len(agents))
        start = time.monotonic()

        tasks = [agent.execute() for agent in agents]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        findings: list[AgentFinding] = []
        for agent, result in zip(agents, results):
            if isinstance(result, Exception):
                logger.error("agent_tier_error", agent=agent.name, error=str(result))
                continue
            findings.append(result)

            # Publish to swarm shared memory
            if result.signals:
                swarm_memory.publish_finding(agent.name, result.model_dump())
                self._total_signals += len(result.signals)

        elapsed = time.monotonic() - start
        logger.info(
            "tier_complete",
            tier=tier_name,
            findings=len(findings),
            elapsed_s=round(elapsed, 2),
        )
        return findings

    async def _ingestion_loop(self) -> None:
        """Run ingestion tier every INGESTION_INTERVAL seconds."""
        while self._running:
            try:
                await self._run_agent_tier(self._ingestion_agents, "ingestion")
                self._last_ingestion = datetime.utcnow()
            except Exception as exc:
                logger.error("ingestion_loop_error", error=str(exc))
            await asyncio.sleep(settings.ingestion_interval)

    async def _analysis_loop(self) -> None:
        """Run analysis tier every ANALYSIS_INTERVAL seconds."""
        # Stagger start to avoid all tiers firing simultaneously
        await asyncio.sleep(60)
        while self._running:
            try:
                await self._run_agent_tier(self._analysis_agents, "analysis")
                self._last_analysis = datetime.utcnow()
            except Exception as exc:
                logger.error("analysis_loop_error", error=str(exc))
            await asyncio.sleep(settings.analysis_interval)

    async def _verification_loop(self) -> None:
        """Run intelligence/verification tier every VERIFICATION_INTERVAL seconds."""
        await asyncio.sleep(120)
        while self._running:
            try:
                await self._run_agent_tier(self._intelligence_agents, "intelligence")
                self._last_verification = datetime.utcnow()

                # Count alerts
                alerts = swarm_memory.list_alerts(active_only=True)
                self._total_alerts = len(alerts)
            except Exception as exc:
                logger.error("verification_loop_error", error=str(exc))
            await asyncio.sleep(settings.verification_interval)

    async def _reporting_loop(self) -> None:
        """Run reporting tier every 60 minutes."""
        await asyncio.sleep(180)
        while self._running:
            try:
                await self._run_agent_tier(self._reporting_agents, "reporting")
                self._last_reporting = datetime.utcnow()
            except Exception as exc:
                logger.error("reporting_loop_error", error=str(exc))
            await asyncio.sleep(3600)

    async def start(self) -> None:
        """Start the swarm orchestrator and all agent loops."""
        if self._running:
            logger.warning("orchestrator_already_running")
            return

        self._initialize_agents()
        self._running = True
        self._start_time = time.time()

        logger.info("orchestrator_starting")

        # Launch all loops concurrently as background tasks
        self._ingestion_task = asyncio.create_task(self._ingestion_loop(), name="ingestion_loop")
        self._analysis_task = asyncio.create_task(self._analysis_loop(), name="analysis_loop")
        self._verification_task = asyncio.create_task(self._verification_loop(), name="verification_loop")
        self._reporting_task = asyncio.create_task(self._reporting_loop(), name="reporting_loop")

        logger.info("orchestrator_started", loops=4)

    async def stop(self) -> None:
        """Gracefully stop all agent loops."""
        self._running = False
        tasks = [
            self._ingestion_task,
            self._analysis_task,
            self._verification_task,
            self._reporting_task,
        ]
        for task in tasks:
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        logger.info("orchestrator_stopped")

    async def run_ingestion_now(self) -> list[AgentFinding]:
        """Trigger an immediate ingestion run (for testing/on-demand)."""
        self._initialize_agents()
        return await self._run_agent_tier(self._ingestion_agents, "ingestion_manual")

    async def run_analysis_now(self) -> list[AgentFinding]:
        """Trigger an immediate analysis run."""
        self._initialize_agents()
        return await self._run_agent_tier(self._analysis_agents, "analysis_manual")

    @property
    def status(self) -> SwarmStatus:
        """Return current swarm status."""
        active_agents = []
        if self._agents_initialized:
            for tier in [
                self._ingestion_agents,
                self._analysis_agents,
                self._intelligence_agents,
                self._reporting_agents,
            ]:
                active_agents.extend(a.name for a in tier)

        uptime = time.time() - self._start_time if self._start_time else 0.0

        return SwarmStatus(
            running=self._running,
            active_agents=active_agents,
            total_signals_today=self._total_signals,
            total_alerts_today=self._total_alerts,
            last_ingestion_run=self._last_ingestion,
            last_analysis_run=self._last_analysis,
            last_verification_run=self._last_verification,
            hf_mount_status={
                "models": settings.hf_models_mount.exists(),
                "data": settings.hf_data_mount.exists(),
                "workspace": settings.hf_workspace_mount.exists(),
            },
            uptime_seconds=uptime,
        )


# Module-level singleton
orchestrator = SwarmOrchestrator()
