FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=UTC
WORKDIR /app
COPY requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt
COPY app ./app
COPY web ./web
COPY artifacts ./artifacts
COPY deploy ./deploy
COPY main.py .
ENV SNIPER_DB_PATH=/tmp/bnb_sniper.db SNIPER_ENABLE_LIVE_FEEDS=1 PORT=8080
EXPOSE 8080
CMD ["python", "deploy/entrypoint.py"]
