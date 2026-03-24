"""Configuration and settings management for HealthGuard Swarm."""

import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API settings
    app_name: str = "HealthGuard Swarm"
    app_version: str = "1.0.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 7860

    # HuggingFace / hf-mount settings
    hf_token: Optional[str] = None
    hf_mount_base: Path = Path("/mnt")
    hf_models_mount: Path = Path("/mnt/models")
    hf_data_mount: Path = Path("/mnt/healthguard-data")
    hf_workspace_mount: Path = Path("/mnt/healthguard-swarm-workspace")

    # HuggingFace model identifiers
    jepa_model_id: str = "facebook/ijepa_vith14_1k"
    reasoning_model_id: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

    # HuggingFace dataset / bucket
    hf_dataset_id: str = "healthguard-swarm/global-health-intelligence"

    # Data source API keys
    gdelt_api_base: str = "https://api.gdeltproject.org/api/v2"
    who_base_url: str = "https://www.who.int/emergencies/disease-outbreak-news"
    cdc_base_url: str = "https://www.cdc.gov/mmwr"
    pubmed_api_base: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    twitter_bearer_token: Optional[str] = None
    reddit_client_id: Optional[str] = None
    reddit_client_secret: Optional[str] = None

    # Satellite data
    sentinel_hub_client_id: Optional[str] = None
    sentinel_hub_client_secret: Optional[str] = None

    # Alert routing
    slack_webhook_url: Optional[str] = None
    pagerduty_api_key: Optional[str] = None
    smtp_host: Optional[str] = None
    smtp_port: int = 587
    smtp_user: Optional[str] = None
    smtp_password: Optional[str] = None
    alert_email_recipients: str = ""

    # Swarm orchestration timings (seconds)
    ingestion_interval: int = 300       # 5 minutes
    analysis_interval: int = 900        # 15 minutes
    verification_interval: int = 1800   # 30 minutes
    consensus_threshold: int = 3        # agents required for alert

    # Security
    api_key: Optional[str] = None
    cors_origins: str = "*"

    # Observability
    prometheus_enabled: bool = True
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
