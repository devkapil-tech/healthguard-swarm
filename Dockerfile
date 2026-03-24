FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    libgdal-dev \
    libffi-dev \
    libssl-dev \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install hf-mount (graceful fallback if install script is unavailable)
RUN curl -fsSL https://raw.githubusercontent.com/huggingface/hf-mount/main/install.sh | sh || \
    echo "hf-mount not available — will use local fallback"

ENV PATH="/root/.local/bin:$PATH"

WORKDIR /app

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Make scripts executable
RUN chmod +x entrypoint.sh setup.sh

# Create mount point directories (populated by hf-mount at runtime)
RUN mkdir -p /mnt/models/ijepa /mnt/models/reasoning \
             /mnt/healthguard-data /mnt/healthguard-swarm-workspace

# HuggingFace Spaces uses port 7860
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

CMD ["./entrypoint.sh"]
