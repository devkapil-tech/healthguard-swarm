#!/bin/bash
# HealthGuard Swarm entrypoint script.
# Mounts hf-mount filesystems (with graceful fallback) then starts the API server.

set -euo pipefail

HF_TOKEN="${HF_TOKEN:-}"
JEPA_MODEL_ID="${JEPA_MODEL_ID:-facebook/ijepa_vith14_1k}"
REASONING_MODEL_ID="${REASONING_MODEL_ID:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
HF_DATASET_ID="${HF_DATASET_ID:-healthguard-swarm/global-health-intelligence}"

HF_MODELS_MOUNT="${HF_MODELS_MOUNT:-/mnt/models}"
HF_DATA_MOUNT="${HF_DATA_MOUNT:-/mnt/healthguard-data}"
HF_WORKSPACE_MOUNT="${HF_WORKSPACE_MOUNT:-/mnt/healthguard-swarm-workspace}"

PORT="${PORT:-7860}"
WORKERS="${WORKERS:-1}"

echo "=== HealthGuard Swarm Starting ==="
echo "Port: $PORT"
echo "Workers: $WORKERS"

# ---------------------------------------------------------------------------
# Mount hf-mount filesystems
# ---------------------------------------------------------------------------
mount_hf() {
    local type=$1
    local repo=$2
    local path=$3

    mkdir -p "$path"

    if command -v hf-mount &>/dev/null; then
        echo "Mounting hf-mount: $repo -> $path"
        if hf-mount start "$type" "$repo" "$path" 2>/dev/null; then
            echo "  [OK] Mounted $repo"
        else
            echo "  [WARN] hf-mount failed for $repo — using local fallback"
        fi
    else
        echo "  [INFO] hf-mount not installed — $path will use local tmp fallback"
    fi
}

# Mount model repos
if [ -n "$HF_TOKEN" ]; then
    export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
    mount_hf repo "$JEPA_MODEL_ID" "$HF_MODELS_MOUNT/ijepa"
    mount_hf repo "$REASONING_MODEL_ID" "$HF_MODELS_MOUNT/reasoning"
    mount_hf bucket "$HF_DATASET_ID" "$HF_DATA_MOUNT"
    mount_hf bucket "$HF_DATASET_ID" "$HF_WORKSPACE_MOUNT"
else
    echo "[INFO] HF_TOKEN not set — skipping hf-mount (local fallback active)"
fi

# ---------------------------------------------------------------------------
# Start FastAPI server
# ---------------------------------------------------------------------------
echo "Starting HealthGuard Swarm API on port $PORT..."

exec uvicorn api.main:app \
    --host 0.0.0.0 \
    --port "$PORT" \
    --workers "$WORKERS" \
    --log-level "${LOG_LEVEL:-info}" \
    --no-access-log
