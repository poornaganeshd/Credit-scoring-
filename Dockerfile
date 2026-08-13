# syntax=docker/dockerfile:1
#
# Multi-stage build. The builder installs into a virtualenv that the runtime
# copies wholesale, so no compiler or build cache ships in the final image.

# --------------------------------------------------------------- builder ----
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Dependency layer first: it changes far less often than the source, so edits
# to `src/` do not re-resolve the whole dependency tree.
COPY pyproject.toml README.md ./
COPY src/creditscore/__init__.py src/creditscore/__init__.py
RUN pip install --upgrade pip && pip install ".[serve,dashboard]"

# Then the real source, installed **non-editable**. An editable install writes
# an absolute path into site-packages (`/build/src`), and the runtime stage
# copies the virtualenv but not the build tree — so an editable install here
# produces an image whose entry point dies on `import creditscore` the instant
# the container starts.
COPY src/ src/
RUN pip install --no-deps --force-reinstall .

# --------------------------------------------------------------- runtime ----
FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    CREDITSCORE_CONFIG=/app/conf/config.yaml

# libgomp is required by XGBoost's OpenMP runtime; curl backs the healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 scoring

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# Only runtime inputs. The package itself lives in the virtualenv's
# site-packages, copied above; shipping `src/` as well would leave two copies
# and invite confusion about which one is imported.
COPY --chown=scoring:scoring conf/ conf/
COPY --chown=scoring:scoring pyproject.toml README.md ./

RUN mkdir -p artifacts/models artifacts/reports artifacts/figures \
             data/raw data/processed audit \
    && chown -R scoring:scoring /app

USER scoring
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["creditscore", "serve", "--host", "0.0.0.0", "--port", "8000"]
