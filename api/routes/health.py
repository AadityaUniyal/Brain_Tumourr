"""
Health and telemetry endpoints.
"""
import sys

from fastapi import APIRouter
from api.schemas.models import HealthResponse
from api.version import APP_VERSION

router = APIRouter(tags=["System Health"])


def _gpu_available() -> bool:
    # Only ask torch if inference already imported it: health checks must stay cheap and must not
    # pull ~300 MB of torch into memory on a cold container.
    torch = sys.modules.get("torch")
    return bool(torch is not None and torch.cuda.is_available())


@router.get("/health", response_model=HealthResponse)
@router.get("/api/v1/health", response_model=HealthResponse)
def get_health():
    gpu = _gpu_available()
    return HealthResponse(
        status="healthy",
        app_name="Sulcus Clinical AI",
        version=APP_VERSION,
        device="cuda" if gpu else "cpu",
        gpu_available=gpu,
    )
