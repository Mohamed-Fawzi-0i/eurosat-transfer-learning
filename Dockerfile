# Small CPU image: python + torch (CPU wheels) + the API dependencies.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/artifacts/model.pt \
    DB_PATH=/app/db/predictions.db

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then the code.
COPY src ./src
COPY app ./app

# The trained checkpoint is mounted at run time (see docker-compose.yml) or
# baked in by removing artifacts/ from .dockerignore.
RUN mkdir -p /app/db

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
