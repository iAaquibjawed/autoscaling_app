# syntax=docker/dockerfile:1
# ML inference API (Flask) — multi-arch friendly base image.
FROM docker.io/library/python:3.11-slim-bookworm

WORKDIR /app

RUN apt-get update -qq && \
    apt-get install --no-install-recommends -y curl && \
    rm -rf /var/lib/apt/lists /var/cache/apt/archives

COPY ml/requirements.txt /app/ml/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/ml/requirements.txt

COPY ml/ /app/ml/

ENV ML_API_PORT=5001
WORKDIR /app/ml
EXPOSE 5001
CMD ["python", "serve_api.py"]
