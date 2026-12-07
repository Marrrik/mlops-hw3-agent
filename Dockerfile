FROM python:3.12.16-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 APP_ROOT=/app \
    PYTHONPATH=/app
WORKDIR /app

COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

COPY pytest.ini ./
COPY nimbus ./nimbus
COPY configs ./configs
COPY prompts ./prompts
COPY data ./data
COPY tests ./tests

ARG APP_VERSION=dev
ENV APP_VERSION=${APP_VERSION}
