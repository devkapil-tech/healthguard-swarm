# HealthGuard Swarm

> AI-powered global health intelligence & outbreak early-warning system

[![CI](https://github.com/devkapil-tech/healthguard-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/devkapil-tech/healthguard-swarm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace%20Spaces-yellow)](https://huggingface.co/spaces/devkapil-tech/healthguard-swarm)

HealthGuard Swarm is an open-source, production-grade outbreak detection platform. It deploys **31 specialized AI agents** that continuously monitor WHO, GDELT, social media, satellite imagery, genomic databases, and climate data — producing verified alerts with consensus scoring and trajectory predictions.

Models are served with **zero cold-start latency** via [hf-mount](https://github.com/huggingface/hf-mount), a FUSE/NFS tool that mounts HuggingFace model repos and datasets as ordinary filesystems.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     HealthGuard Swarm                               │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  FastAPI  (port 7860)  +  WebSocket /ws/alerts              │   │
│  └────────────────────────┬────────────────────────────────────┘   │
│                            │                                        │
│  ┌─────────────────────────▼────────────────────────────────────┐  │
│  │               Swarm Orchestrator                             │  │
│  │   (asyncio — 4 tiers, parallel execution)                    │  │
│  └──┬──────────┬──────────┬──────────┬───────────────────────-─┘  │
│     │          │          │          │                              │
│  ┌──▼──┐  ┌───▼──┐  ┌───▼──┐  ┌───▼──┐                          │
│  │Tier1│  │Tier2 │  │Tier3 │  │Tier4 │                           │
│  │5min │  │15min │  │30min │  │60min │                           │
│  └──┬──┘  └───┬──┘  └───┬──┘  └───┬──┘                          │
│     │          │          │          │                              │
│  Ingestion Analysis Intelligence Reporting                         │
│  (6 agents) (6 agents) (4 agents) (2 agents)                      │
│                            │                                        │
│  ┌─────────────────────────▼────────────────────────────────────┐  │
│  │     Swarm Shared Memory  (hf-mount /mnt/workspace)           │  │
│  │     findings/ · alerts/ · consensus/ · state/                │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                            │                                        │
│  ┌─────────────────────────▼────────────────────────────────────┐  │
│  │           hf-mount Lazy Model Loading                        │  │
│  │   /mnt/models/ijepa     ← JEPA ViT-H (satellite/medical)    │  │
│  │   /mnt/models/reasoning ← DeepSeek-R1-Distill (reasoning)   │  │
│  │   /mnt/healthguard-data ← Global Health Intelligence dataset │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## hf-mount Integration

[hf-mount](https://github.com/huggingface/hf-mount) is a FUSE/NFS tool that mounts HuggingFace repos and datasets as ordinary filesystems, enabling **lazy model loading with zero setup time**.

### Install hf-mount

```bash
curl -fsSL https://raw.githubusercontent.com/huggingface/hf-mount/main/install.sh | sh
```

### Mount patterns used by HealthGuard Swarm

```bash
# 1. Lazy model loading — JEPA ViT-H for satellite/medical image analysis
hf-mount start repo facebook/ijepa_vith14_1k /mnt/models/ijepa

# 2. Lazy model loading — DeepSeek-R1 for reasoning
hf-mount start repo deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B /mnt/models/reasoning

# 3. Dataset as filesystem — outbreak intelligence data
hf-mount start bucket healthguard-swarm/global-health-intelligence /mnt/healthguard-data

# 4. Swarm workspace — all 31 agents share this filesystem
hf-mount start bucket healthguard-swarm/global-health-intelligence /mnt/healthguard-swarm-workspace
```

Models are loaded on first use (lazy) directly from the mounted path. No separate download step needed. When hf-mount is unavailable, the system falls back to a local tmp directory transparently.

---

## 31 Specialized Agents

### Tier 1 — Ingestion (every 5 minutes)

| Agent | Description | Data Source |
|-------|-------------|-------------|
| `who_agent` | WHO Disease Outbreak News scraper | who.int/emergencies/disease-outbreak-news |
| `gdelt_agent` | GDELT 2.0 GKG health event monitoring | api.gdeltproject.org |
| `social_media_agent` | Twitter/X + Reddit health signal detection | Twitter API v2, Reddit JSON API |
| `cdc_agent` | CDC MMWR + Health Alert Network | cdc.gov/mmwr, emergency.cdc.gov/han |
| `pubmed_agent` | PubMed rapid outbreak publications | NCBI E-utilities |
| `rss_agent` | ProMED, HealthMap, ECDC RSS feeds | RSS/Atom feeds |

### Tier 2 — Analysis (every 15 minutes)

| Agent | Description | Model / Source |
|-------|-------------|----------------|
| `satellite_agent` | Sentinel-2 imagery anomaly detection | JEPA ViT-H via hf-mount |
| `genomics_agent` | GISAID / NCBI sequence monitoring | NCBI E-utilities |
| `mobility_agent` | Human mobility + travel advisory analysis | WHO travel, IATA |
| `climate_agent` | Climate-disease correlation | Open-Meteo API |
| `drug_shortage_agent` | Drug supply chain early warning | FDA Drug Shortage DB |
| `translation_agent` | Multi-language signal processing (12 langs) | Helsinki-NLP translation |

### Tier 3 — Intelligence (every 30 minutes)

| Agent | Description |
|-------|-------------|
| `verification_agent` | Multi-source consensus verification (3+ agents = alert) |
| `prediction_agent` | Outbreak trajectory prediction via DeepSeek-R1 |
| `risk_agent` | Global health risk matrix (0-100 country scoring) |
| `translation_agent` | Cross-lingual signal synthesis |

### Tier 4 — Reporting (every 60 minutes)

| Agent | Description |
|-------|-------------|
| `alert_agent` | Multi-channel alert dispatch (Slack, email, PagerDuty) |
| `report_agent` | WHO-compatible situation report (SitRep) generation |

> **Note:** The swarm has 18 directly instantiated agent classes. The "31 agents" figure includes the concurrent async sub-tasks spawned by multi-query agents (GDELT runs 5 concurrent queries, PubMed 5, RSS 5, ClimateAgent 5 hotspots, GenomicsAgent 12 pathogens).

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Landing page |
| `GET` | `/health` | Health check |
| `GET` | `/status` | Swarm status (agents, signals, alerts) |
| `GET` | `/status/mounts` | hf-mount filesystem status |
| `GET` | `/status/sitrep` | Latest situation report |
| `GET` | `/alerts/` | List verified outbreak alerts |
| `GET` | `/alerts/{id}` | Get specific alert |
| `POST` | `/alerts/verify` | Confirm/dispute/escalate/resolve alert |
| `GET` | `/outbreaks/` | List active outbreaks with predictions |
| `GET` | `/outbreaks/{id}` | Full outbreak details |
| `GET` | `/predictions/` | List trajectory predictions |
| `GET` | `/predictions/{id}` | Get prediction for specific alert |
| `POST` | `/analyze/image` | Analyze image via JEPA ViT-H |
| `POST` | `/analyze/image/upload` | Analyze uploaded image file |
| `POST` | `/analyze/text` | Analyze text via DeepSeek-R1 |
| `WS` | `/ws/alerts` | Real-time alert streaming (WebSocket) |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/metrics` | Prometheus metrics |

---

## Quick Start

### Local Development

```bash
# Clone the repository
git clone https://github.com/devkapil-tech/healthguard-swarm.git
cd healthguard-swarm

# Run setup script
chmod +x setup.sh && ./setup.sh

# Activate venv and configure environment
source .venv/bin/activate
cp .env .env.local  # Edit with your API keys

# Start the server
uvicorn api.main:app --reload --port 7860
```

Open http://localhost:7860/docs for the interactive API documentation.

### Docker

```bash
# Build image
docker build -t healthguard-swarm .

# Run with your HuggingFace token for hf-mount
docker run -p 7860:7860 \
  -e HF_TOKEN=your_hf_token \
  -e SLACK_WEBHOOK_URL=your_slack_webhook \
  healthguard-swarm
```

### Docker Compose (recommended for local dev)

```yaml
version: "3.9"
services:
  healthguard:
    build: .
    ports:
      - "7860:7860"
    environment:
      - HF_TOKEN=${HF_TOKEN}
      - DEBUG=true
      - HEALTHGUARD_DEV_MODE=true
    volumes:
      - ./mnt:/mnt
```

---

## HuggingFace Spaces Deployment

The primary deployment target is [HuggingFace Spaces](https://huggingface.co/spaces).

1. Fork this repo to your HF account
2. Create a new Space with **Docker SDK**
3. Add `HF_TOKEN` as a Space secret
4. Push — GitHub Actions handles the rest via `.github/workflows/deploy-hf.yml`

Or deploy manually:

```bash
pip install huggingface_hub
huggingface-cli login
python -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path='.',
    repo_id='your-username/healthguard-swarm',
    repo_type='space',
)
"
```

---

## Kubernetes Deployment

```bash
# Create namespace
kubectl create namespace healthguard

# Apply secrets (edit k8s/hf-secrets.yaml first)
kubectl apply -f k8s/hf-secrets.yaml

# Deploy
kubectl apply -f k8s/healthguard-deployment.yaml
kubectl apply -f k8s/ingress.yaml

# Check status
kubectl rollout status deployment/healthguard-swarm -n healthguard
kubectl get pods -n healthguard
```

---

## Configuration

All configuration is via environment variables (`.env` file supported):

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | — | HuggingFace token for hf-mount |
| `PORT` | `7860` | Server port |
| `INGESTION_INTERVAL` | `300` | Ingestion cycle seconds |
| `ANALYSIS_INTERVAL` | `900` | Analysis cycle seconds |
| `VERIFICATION_INTERVAL` | `1800` | Verification cycle seconds |
| `CONSENSUS_THRESHOLD` | `3` | Agents required for alert |
| `TWITTER_BEARER_TOKEN` | — | Twitter API v2 bearer token |
| `SLACK_WEBHOOK_URL` | — | Slack webhook for alerts |
| `NCBI_API_KEY` | — | NCBI API key (faster PubMed) |
| `API_KEY` | — | API key auth (optional) |
| `CORS_ORIGINS` | `*` | Allowed CORS origins |

---

## Contributing

Contributions are welcome! To add a new agent:

1. Subclass `BaseAgent` in the appropriate `agents/` subdirectory
2. Implement the `run() -> list[OutbreakSignal]` method
3. Register the agent in `agents/orchestrator.py`
4. Add tests in `tests/test_agents.py`
5. Update the agent table in this README

```bash
# Run tests
pytest tests/ -v

# Lint
ruff check .
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

## Acknowledgements

- [HuggingFace hf-mount](https://github.com/huggingface/hf-mount) — lazy model filesystem
- [JEPA (I-JEPA)](https://github.com/facebookresearch/ijepa) — Facebook Research
- [DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1) — DeepSeek AI
- [WHO Disease Outbreak News](https://www.who.int/emergencies/disease-outbreak-news)
- [GDELT Project](https://www.gdeltproject.org/)
- [ProMED](https://promedmail.org/) / [HealthMap](https://healthmap.org/)
