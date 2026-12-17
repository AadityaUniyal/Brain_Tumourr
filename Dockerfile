# Sulcus serving image (published to ghcr.io; the live demo runs it as a Hugging Face Docker Space, see deploy/huggingface/).
#
# Three stages so the runtime image carries no torch and no node:
#   web     builds the React frontend (web/ -> web/dist)
#   export  loads the git-tracked PyTorch checkpoint, verifies its sha256 against models/model_registry.json, and
#           exports the ONNX serving bundle with ONNX-vs-PyTorch parity checks (the build fails on drift), then the
#           int8 copy the browser runs on the user's device
#   runtime ONNX Runtime + numpy + FastAPI, serving /api/v2 and the built frontend

# ---------------------------------------------------------------------------------------------------------- web
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# ------------------------------------------------------------------------------------------------------- export
FROM python:3.11-slim AS export
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install "numpy<3" "onnx>=1.15" "onnxruntime>=1.17"
COPY models/model_registry.json models/model_registry.json
COPY models/checkpoints/neurovision_dualhead_best.pt models/checkpoints/neurovision_dualhead_best.calibration.json models/checkpoints/neurovision_dualhead_best.ood.npz models/checkpoints/
COPY src/__init__.py src/__init__.py
COPY src/models/ src/models/
COPY src/serving/__init__.py src/serving/gradcam.py src/serving/
COPY scripts/export_serving_bundle.py scripts/
# Refuse to build from a checkpoint that does not match the registry.
RUN python -c "import hashlib, json, sys; m = json.load(open('models/model_registry.json'))['active_production_models'][0]; h = hashlib.sha256(open(m['checkpoint_relpath'], 'rb').read()).hexdigest(); sys.exit(0 if h == m['sha256'] else 'checkpoint sha256 mismatch: ' + h)"
RUN python scripts/export_serving_bundle.py
# The on-device (browser) copy: the measured int8 network, calibration, Grad-CAM head and OOD statistics, plus .gz copies.
# Copied after the export so that changing them does not redo it. The build refuses an int8 file whose hash is not the
# one in the parity report.
COPY scripts/build_browser_model.py scripts/
COPY models/browser/slice_int8.onnx models/browser/
COPY reports/metrics/on_device_int8.json reports/metrics/
RUN python scripts/build_browser_model.py --serving models/serving --out /app/web_model

# ------------------------------------------------------------------------------------------------------ runtime
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    ORT_NUM_THREADS=2 \
    MALLOC_ARENA_MAX=2 \
    SULCUS_ENABLE_V1=0 \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 sulcus

WORKDIR /app
COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY api/ ./api/
COPY src/ ./src/
COPY models/model_registry.json ./models/model_registry.json
COPY reports/metrics/ ./reports/metrics/
COPY reports/explorer/ ./reports/explorer/
COPY --from=export /app/models/serving/ ./models/serving/
COPY --from=web /web/dist/ ./web/dist/
COPY --from=export /app/web_model/ ./web/dist/model/

USER sulcus
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# One worker: the ONNX session (~90 MB) is per process. Scale with replicas, not workers.
CMD ["sh", "-c", "exec uvicorn api.app:app --host 0.0.0.0 --port ${PORT} --workers 1"]
