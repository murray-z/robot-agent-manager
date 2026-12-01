FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN pip install \
    "fastapi>=0.115" \
    "uvicorn[standard]>=0.30" \
    "pydantic>=2.8" \
    "PyYAML>=6.0" \
    "httpx>=0.27" \
    "websockets>=12" \
    "aiosqlite>=0.20" \
    "openai>=1.40" \
    "watchdog>=4.0" \
    "numpy>=1.26"

COPY app ./app
COPY config ./config
COPY sim_client ./sim_client

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
