# VisionLab web application. Works on any Docker host (Render, Koyeb, Fly.io, a VPS, ...).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg \
    VISIONLAB_DATA_DIR=/tmp/visionlab
WORKDIR /app

COPY requirements-server.txt .
RUN pip install -r requirements-server.txt

COPY . .
RUN useradd -m -u 1000 visionlab && mkdir -p /tmp/visionlab && chown -R visionlab /app /tmp/visionlab
USER visionlab

# One worker on purpose: job queue and progress live in this process's memory.
EXPOSE 7860
CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --timeout-keep-alive 30"]
