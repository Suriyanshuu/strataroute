# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS builder

WORKDIR /app
RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY artifacts ./artifacts

RUN uv venv /opt/venv && \
    VIRTUAL_ENV=/opt/venv uv pip install --no-cache .

# Train default calibrated router artifact inside the image for zero-cold-start startup
RUN /opt/venv/bin/python -m strataroute.ml.train

FROM python:3.12-slim AS runtime

WORKDIR /app
RUN useradd --create-home --shell /bin/bash strataroute

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/artifacts /app/artifacts
COPY src ./src
COPY benchmarks/results ./benchmarks/results

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    STRATAROUTE_ARTIFACT_DIR="/app/artifacts"

USER strataroute
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/healthz')"

CMD ["sh", "-c", "uvicorn strataroute.gateway.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 2"]
