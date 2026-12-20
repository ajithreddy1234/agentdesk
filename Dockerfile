# Both install paths start from an empty Python environment.
ARG INSTALL=online
FROM python:3.12-slim AS base
WORKDIR /app
COPY requirements.txt .

FROM base AS online
ENV UV_LINK_MODE=copy UV_HTTP_TIMEOUT=180
RUN --mount=type=cache,target=/root/.cache/pip pip install uv
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system torch --index-url https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --system -r requirements.txt
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Supply a local build context named assets for a network-free installation.
FROM scratch AS assets
FROM base AS offline
RUN --network=none --mount=type=bind,from=assets,target=/assets \
    pip install --no-cache-dir --no-index --find-links=/assets/wheels -r requirements.txt \
    && pip check
COPY --from=assets /model/ /root/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/

FROM ${INSTALL} AS runtime
ENV HF_HUB_OFFLINE=1
RUN --network=none python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
COPY . .
EXPOSE 8000
CMD ["sh", "-c", "python -m app.seed --if-empty && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
