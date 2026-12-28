# Multi-stage production Dockerfile for Hasm-decision (non-root, zero baked secrets/weights)
FROM python:3.11-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install ".[server]"

FROM python:3.11-slim AS runtime

RUN groupadd --system nonroot && useradd --system --gid nonroot --home /app nonroot
WORKDIR /app

COPY --from=builder /install /usr/local
COPY --chown=nonroot:nonroot schemas ./schemas
COPY --chown=nonroot:nonroot registry ./registry

ENV HASM_PACK_DIR=/models \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER nonroot
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')" || exit 1

CMD ["hasm-decision", "serve", "--host", "0.0.0.0", "--port", "8080"]
