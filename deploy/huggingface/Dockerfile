# Hugging Face Spaces Docker SDK image (always-free 2 vCPU / 16 GB RAM on port 7860)
FROM python:3.12-slim AS builder

WORKDIR /app
RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY artifacts ./artifacts

RUN uv venv /opt/venv && \
    VIRTUAL_ENV=/opt/venv uv pip install --no-cache . && \
    /opt/venv/bin/python -m strataroute.ml.train

FROM python:3.12-slim AS runtime

WORKDIR /app
RUN useradd -m -u 1000 user

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/artifacts /app/artifacts
COPY src ./src
COPY benchmarks/results ./benchmarks/results

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    STRATAROUTE_ARTIFACT_DIR="/app/artifacts"

USER user
EXPOSE 7860

CMD ["uvicorn", "strataroute.gateway.app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "2"]
