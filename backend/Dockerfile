FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src/__init__.py /app/src/__init__.py
COPY src/config.py /app/src/config.py
COPY src/inference.py /app/src/inference.py
COPY src/ops_agent.py /app/src/ops_agent.py
COPY backend/__init__.py /app/backend/__init__.py
COPY backend/main.py /app/backend/main.py
COPY artifacts/ /app/artifacts/

ARG MODELS_RELEASE_URL=https://github.com/blazingarrows1525/aeropulse-stgn/releases/download/v4.0-models/aeropulse-serve-models.tar.gz
RUN mkdir -p /app/models && \
    curl -fsSL "$MODELS_RELEASE_URL" | tar -xz -C /app/models && \
    test -f /app/models/serve_bundle.json && \
    ls -lh /app/models

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]
