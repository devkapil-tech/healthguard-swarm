"""Data source registry for HealthGuard Swarm."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DataSource:
    """Metadata about a health intelligence data source."""

    id: str
    name: str
    category: str
    url: str
    update_frequency_minutes: int
    requires_auth: bool = False
    auth_env_var: Optional[str] = None
    description: str = ""
    tags: list[str] = field(default_factory=list)
    is_active: bool = True


DATA_SOURCE_REGISTRY: list[DataSource] = [
    DataSource(
        id="who_don",
        name="WHO Disease Outbreak News",
        category="official",
        url="https://www.who.int/emergencies/disease-outbreak-news",
        update_frequency_minutes=60,
        description="Official WHO outbreak notifications",
        tags=["who", "official", "global"],
    ),
    DataSource(
        id="gdelt_gkg",
        name="GDELT Global Knowledge Graph",
        category="media",
        url="https://api.gdeltproject.org/api/v2",
        update_frequency_minutes=15,
        description="Global news and event monitoring",
        tags=["media", "global", "real-time"],
    ),
    DataSource(
        id="cdc_mmwr",
        name="CDC Morbidity and Mortality Weekly Report",
        category="official",
        url="https://www.cdc.gov/mmwr",
        update_frequency_minutes=10080,  # weekly
        description="CDC weekly epidemiological surveillance",
        tags=["cdc", "us", "official"],
    ),
    DataSource(
        id="cdc_han",
        name="CDC Health Alert Network",
        category="official",
        url="https://emergency.cdc.gov/han/",
        update_frequency_minutes=60,
        description="CDC urgent health alerts",
        tags=["cdc", "alert", "us"],
    ),
    DataSource(
        id="pubmed",
        name="PubMed NCBI",
        category="scientific",
        url="https://pubmed.ncbi.nlm.nih.gov",
        update_frequency_minutes=60,
        description="Biomedical literature rapid publications",
        tags=["research", "scientific"],
    ),
    DataSource(
        id="promed",
        name="ProMED",
        category="surveillance",
        url="https://promedmail.org",
        update_frequency_minutes=120,
        description="Program for Monitoring Emerging Diseases",
        tags=["surveillance", "global"],
    ),
    DataSource(
        id="healthmap",
        name="HealthMap",
        category="surveillance",
        url="https://healthmap.org",
        update_frequency_minutes=60,
        description="Real-time global disease alerts",
        tags=["surveillance", "global", "automated"],
    ),
    DataSource(
        id="twitter_social",
        name="Twitter/X Social Media",
        category="social",
        url="https://api.twitter.com/2",
        update_frequency_minutes=5,
        requires_auth=True,
        auth_env_var="TWITTER_BEARER_TOKEN",
        description="Twitter health signal monitoring",
        tags=["social", "real-time"],
    ),
    DataSource(
        id="reddit",
        name="Reddit",
        category="social",
        url="https://www.reddit.com",
        update_frequency_minutes=10,
        description="Reddit health community monitoring (public API)",
        tags=["social", "community"],
    ),
    DataSource(
        id="sentinel2",
        name="Sentinel-2 Satellite Imagery",
        category="satellite",
        url="https://scihub.copernicus.eu",
        update_frequency_minutes=720,
        description="ESA Sentinel-2 optical satellite imagery",
        tags=["satellite", "imagery"],
    ),
    DataSource(
        id="gisaid",
        name="GISAID EpiCoV",
        category="genomics",
        url="https://gisaid.org",
        update_frequency_minutes=1440,
        requires_auth=True,
        auth_env_var="GISAID_TOKEN",
        description="Global pathogen genome database",
        tags=["genomics", "sequences"],
    ),
    DataSource(
        id="ncbi_genbank",
        name="NCBI GenBank",
        category="genomics",
        url="https://www.ncbi.nlm.nih.gov/genbank/",
        update_frequency_minutes=720,
        description="NCBI nucleotide sequence database",
        tags=["genomics", "public"],
    ),
    DataSource(
        id="open_meteo",
        name="Open-Meteo Climate API",
        category="climate",
        url="https://api.open-meteo.com",
        update_frequency_minutes=360,
        description="Free open-source weather forecasting API",
        tags=["climate", "weather", "free"],
    ),
    DataSource(
        id="fda_shortages",
        name="FDA Drug Shortage Database",
        category="supply_chain",
        url="https://api.fda.gov/drug/shortages.json",
        update_frequency_minutes=1440,
        description="US FDA drug shortage notifications",
        tags=["drugs", "supply", "us"],
    ),
    DataSource(
        id="ecdc",
        name="ECDC Epidemic Intelligence",
        category="official",
        url="https://www.ecdc.europa.eu",
        update_frequency_minutes=120,
        description="European Centre for Disease Prevention and Control",
        tags=["europe", "official"],
    ),
]


def get_source(source_id: str) -> DataSource | None:
    """Get a data source by ID."""
    return next((s for s in DATA_SOURCE_REGISTRY if s.id == source_id), None)


def get_sources_by_category(category: str) -> list[DataSource]:
    """Get all sources in a category."""
    return [s for s in DATA_SOURCE_REGISTRY if s.category == category and s.is_active]


def list_all_sources() -> list[dict]:
    """Return all sources as dicts for API responses."""
    return [
        {
            "id": s.id,
            "name": s.name,
            "category": s.category,
            "url": s.url,
            "update_frequency_minutes": s.update_frequency_minutes,
            "requires_auth": s.requires_auth,
            "is_active": s.is_active,
            "tags": s.tags,
        }
        for s in DATA_SOURCE_REGISTRY
    ]
