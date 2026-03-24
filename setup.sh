#!/bin/bash
# HealthGuard Swarm — Development Setup Script
# Sets up a local development environment.

set -euo pipefail

echo "=== HealthGuard Swarm — Dev Setup ==="

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required="3.11"
echo "Python version: $python_version (required >= $required)"

# Create virtualenv if not exists
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtualenv
source .venv/bin/activate
echo "Activated: $VIRTUAL_ENV"

# Upgrade pip
pip install --upgrade pip --quiet

# Install dependencies
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Install dev tools
pip install ruff pytest pytest-asyncio httpx --quiet

# Try to install hf-mount (optional)
echo ""
echo "Installing hf-mount (optional, for local model lazy loading)..."
if curl -fsSL https://raw.githubusercontent.com/huggingface/hf-mount/main/install.sh | sh 2>/dev/null; then
    echo "  [OK] hf-mount installed"
else
    echo "  [INFO] hf-mount installation skipped — local fallback will be used"
fi

# Create .env from template if not exists
if [ ! -f ".env" ]; then
    echo ""
    echo "Creating .env from template..."
    cat > .env << 'EOF'
# HealthGuard Swarm — Environment Variables
# Copy this file and fill in your values

# HuggingFace
HF_TOKEN=your_hf_token_here
HF_DATASET_ID=healthguard-swarm/global-health-intelligence

# Mount paths (defaults work for Docker; adjust for local dev)
HF_MODELS_MOUNT=/mnt/models
HF_DATA_MOUNT=/mnt/healthguard-data
HF_WORKSPACE_MOUNT=/mnt/healthguard-swarm-workspace

# API
PORT=7860
LOG_LEVEL=INFO
DEBUG=false
# API_KEY=your_secret_api_key  # Optional: enables API key auth

# Data source API keys (optional — agents degrade gracefully without them)
# TWITTER_BEARER_TOKEN=
# REDDIT_CLIENT_ID=
# REDDIT_CLIENT_SECRET=
# NCBI_API_KEY=
# SENTINEL_HUB_CLIENT_ID=
# SENTINEL_HUB_CLIENT_SECRET=
# GISAID_TOKEN=

# Alert routing (optional)
# SLACK_WEBHOOK_URL=
# SMTP_HOST=
# SMTP_USER=
# SMTP_PASSWORD=
# ALERT_EMAIL_RECIPIENTS=

# CORS
CORS_ORIGINS=*
EOF
    echo "  .env created — edit it with your credentials"
fi

# Create local mount directories for development
mkdir -p /tmp/healthguard/{models/ijepa,models/reasoning,data,workspace} 2>/dev/null || true

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Quick start:"
echo "  source .venv/bin/activate"
echo "  cp .env .env.local  # edit with your credentials"
echo "  uvicorn api.main:app --reload --port 7860"
echo ""
echo "Run tests:"
echo "  pytest tests/ -v"
echo ""
echo "API docs:"
echo "  http://localhost:7860/docs"
