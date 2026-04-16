# ── vLLM official image (CUDA 12.x, PyTorch, vLLM pre-installed) ─────────────
# https://hub.docker.com/r/vllm/vllm-openai/tags
FROM vllm/vllm-openai:v0.14.1

# ── Non-root user ─────────────────────────────────────────────────────────────
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /models/.cache/huggingface && \
    chown -R appuser:appuser /models

WORKDIR /app

# ── Install uv ────────────────────────────────────────────────────────────────
RUN pip install uv

# ── Install Python extras via uv (locked, reproducible) ──────────────────────
COPY pyproject.toml uv.lock ./
RUN uv pip install --system -r pyproject.toml

# ── Install package ───────────────────────────────────────────────────────────
COPY src/ ./src/
COPY scripts/ ./scripts/
RUN uv pip install --system --no-deps -e .

USER appuser

# ── Runtime env ───────────────────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/.cache/huggingface \
    CUDA_VISIBLE_DEVICES=1 \
    MODEL_ID="microsoft/phi-4" \
    MODEL_DIR="/models/phi-4" \
    HF_TOKEN=

# Mount point for pre-downloaded model weights and HF cache
VOLUME ["/models"]

EXPOSE 8000

ENTRYPOINT []
CMD ["sh", "-c", \
     "python3 /app/scripts/download_model.py && \
      python3 /app/scripts/start_server.py"]
