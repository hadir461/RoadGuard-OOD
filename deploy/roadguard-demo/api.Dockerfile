FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-api.txt ./
RUN python -m pip install -r requirements-api.txt prometheus-client==0.26.0 && python -m pip check
COPY src/ ./src/
COPY deploy/roadguard-demo/monitoring.py deploy/roadguard-demo/entrypoint.py ./
CMD ["python","-m","uvicorn","entrypoint:app","--host","0.0.0.0","--port","8000","--workers","1"]
