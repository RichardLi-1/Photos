# Public photo-search demo: FastAPI + onnxruntime + numpy, read-only bundle, no torch.
# Build context = the directory written by `search/demo/stage.py OUT` (not the repo root):
#   OUT/Dockerfile  OUT/requirements.txt  OUT/app/{photosearch,mock_agent.py,llm_planner.py,demo,web}  OUT/bundle/
#   docker build -t photos-demo OUT && docker run --rm -p 8080:8080 -e DEMO_ALLOWED_HOSTS=localhost photos-demo
FROM python:3.11.14-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    OMP_NUM_THREADS=1 \
    ORT_THREADS=1 \
    DEMO_BUNDLE=/bundle \
    DEMO_WEB=/app/web \
    HOST=0.0.0.0 \
    PORT=8080

WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
# onnxruntime ships its quantization/transformers tooling and tests: not needed to run a model
RUN pip install --no-compile -r /tmp/requirements.txt \
 && rm -rf /tmp/requirements.txt \
    /usr/local/lib/python3.11/site-packages/onnxruntime/tools \
    /usr/local/lib/python3.11/site-packages/onnxruntime/transformers \
    /usr/local/lib/python3.11/site-packages/onnxruntime/quantization \
    /usr/local/lib/python3.11/site-packages/onnxruntime/datasets \
 && find /usr/local/lib/python3.11 -depth -name '__pycache__' -type d -exec rm -rf {} + \
 && useradd --uid 1000 --create-home --shell /usr/sbin/nologin app

# Optional planner model for the photo agent (search/llm_planner.py): Qwen3-4B-Instruct-2507 Q4_K_M GGUF, Apache-2.0
# (docs/data-and-licenses.md). The builder fetches it from Hugging Face at a pinned revision and checks size + SHA-256,
# so it never goes through the build-context upload. 2.5 GB, so only with --build-arg WITH_LLM=1 (fly.toml sets it);
# the server leaves it unused unless DEMO_AGENT_LLM=1. Before `COPY app`, so code changes don't refetch it.
ARG WITH_LLM=0
ARG LLM_URL=https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
ARG LLM_SHA256=3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
ARG LLM_SIZE=2497281120
COPY app/demo/fetch_model.py /tmp/fetch_model.py
RUN if [ "$WITH_LLM" = "1" ]; then \
      python /tmp/fetch_model.py --url "$LLM_URL" --sha256 "$LLM_SHA256" --size "$LLM_SIZE" \
        --out /models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf; \
    fi \
 && rm /tmp/fetch_model.py

COPY --chown=1000:1000 app /app
COPY --chown=1000:1000 bundle /bundle

# uid 1000: required by Hugging Face Spaces, harmless elsewhere. The bundle is read-only at runtime; the server
# writes only temp copies of library.sqlite under /tmp: one shared (~10 MB) plus one per live visitor sandbox
# (~1.5 MB each, at most DEMO_SANDBOXES, deleted after 30 min idle).
USER 1000
EXPOSE 8080
CMD ["python", "/app/demo/demo_server.py"]
