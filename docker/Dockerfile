# syntax=docker/dockerfile:1.7
# One image for every Python service (MLflow server, trainer, variants, router,
# analyzer, simulator, analysis). The service is chosen by the compose `command`.
FROM python:3.12.16-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Dependencies first: this layer is rebuilt only when requirements change.
COPY requirements.txt requirements.lock* ./
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ -f requirements.lock ]; then pip install -r requirements.txt -c requirements.lock; \
    else pip install -r requirements.txt; fi

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e .

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data /state /mlflow /reports \
    && chown -R app:app /app /data /state /mlflow /reports
USER app

EXPOSE 8000
CMD ["python", "-c", "print('set a command in compose.yaml')"]
