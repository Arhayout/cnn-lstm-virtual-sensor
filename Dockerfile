FROM python:3.11-slim AS base

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[torch]" 2>/dev/null || pip install --no-cache-dir -e "."

COPY src/ src/
COPY configs/ configs/

FROM base AS inference
COPY scripts/serve.py .
EXPOSE 8080
CMD ["python", "serve.py"]
