# Production container for Sulcus (Azure Container Apps; image published to ghcr.io)
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    # One small CPU instance: limit BLAS/OpenMP thread pools (each pool reserves memory per thread)
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    MPLBACKEND=Agg \
    PORT=8000

# Install system dependencies for OpenCV and medical imaging
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch first: the default PyPI wheel on Linux bundles CUDA (several GB on disk, more RSS),
# which a CPU-only host can never use. requirements.txt then sees torch/torchvision already satisfied.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements.txt setup.py ./
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

# Copy source code, runtime model artefacts (git-tracked checkpoints) and frontend
COPY src/ ./src/
COPY api/ ./api/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY models/ ./models/
COPY frontend/ ./frontend/

# Refuse to build an image that would serve an untrained or unregistered model: the checkpoint must
# exist and match the sha256 recorded in models/model_registry.json.
RUN python -c "import hashlib, json; [print('checkpoint verified', m['checkpoint_relpath'], (lambda h, exp, p: h[:12] if h == exp else (_ for _ in ()).throw(AssertionError((p, h, exp))))(hashlib.sha256(open(m['checkpoint_relpath'], 'rb').read()).hexdigest(), m['sha256'], m['checkpoint_relpath'])) for m in json.load(open('models/model_registry.json'))['active_production_models']]"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# A single worker: every worker holds its own copy of torch and the model, and two of them
# do not fit in 512 MB. Scale with instances, not workers, on small plans.
CMD ["sh", "-c", "exec uvicorn api.app:app --host 0.0.0.0 --port ${PORT} --workers ${WEB_CONCURRENCY:-1}"]
