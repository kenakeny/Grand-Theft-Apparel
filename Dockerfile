FROM ghcr.io/astral-sh/uv:0.11.19 AS uv
FROM node:22-slim AS frontend
WORKDIR /build
COPY package.json package-lock.json ./
RUN npm ci
COPY vite.config.js ./
COPY frontend/ frontend/
RUN npm run build

FROM python:3.12-slim AS dependencies
COPY --from=uv /uv /bin/uv
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv export --locked --no-dev --no-emit-project --output-file /runtime.txt

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app:/models \
    PORT=8000 \
    CAPTION_MODELS='{"Intermediate ViT Fusion":"caption_models.intermediate_vit","Late ViT Fusion":"caption_models.late_vit","Early CNN Fusion":"caption_models.early_cnn","Late CNN Fusion":"caption_models.late_cnn"}'

WORKDIR /app
COPY --from=dependencies /runtime.txt /tmp/runtime.txt
RUN pip install --no-cache-dir -r /tmp/runtime.txt && rm -f /tmp/runtime.txt

COPY app.py .
COPY caption_models/ caption_models/
COPY onnx_models/ onnx_models/
COPY data/config.json data/config.json
COPY data/tokenizer/tokenizer.json data/tokenizer/tokenizer.json
COPY fashion-cnn-phase2/vocabulary.json fashion-cnn-phase2/vocabulary.json
COPY fashion-cnn-phase2/caption_settings.json fashion-cnn-phase2/caption_settings.json
COPY static/ static/
COPY --from=frontend /build/static/index.html static/index.html
COPY --from=frontend /build/static/assets/ static/assets/

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/healthz', timeout=2).close()"]
CMD ["sh", "-c", "exec python -m uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
