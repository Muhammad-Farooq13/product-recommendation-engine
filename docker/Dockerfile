# =============================================================================
# Product Recommendation Engine - Production Docker Image
#
# Like the other repos in this series, this pipeline needs no external
# network access to build -- synthetic data generation and model training
# (a from-scratch numpy/scipy ALS implementation, no GPU or heavy ML
# framework) are all local and fast. The image runs the full pipeline at
# build time, so a broken pipeline fails the build rather than shipping a
# stale or missing model silently.
# =============================================================================

FROM python:3.12-slim AS builder

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY configs/ ./configs/
COPY src/ ./src/

ENV PATH=/root/.local/bin:$PATH PYTHONPATH=/build
RUN python -m src.data_generation.generate_data --config configs/config.yaml \
    && python -m src.models.train --config configs/config.yaml

# -----------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY --from=builder /root/.local /home/appuser/.local
COPY --from=builder /build/artifacts/models/ ./artifacts/models/
COPY --from=builder /build/data/raw/ ./data/raw/
ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY src/ ./src/
COPY configs/ ./configs/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8003

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8003/health')" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8003"]
