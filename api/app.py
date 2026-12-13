"""
FastAPI entry point.

- /api/v2/*  torch-free routes used by the new frontend (web/dist, served at /).
- /api/v1/*  legacy routes (need torch). Mounted only when torch is installed, or forced with SULCUS_ENABLE_V1=1/0.
             The legacy frontend is then served at /legacy/.
"""
import importlib.util
import mimetypes
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.routes.health import router as health_router
from api.routes.v2 import APP_VERSION, router as v2_router

ROOT = Path(__file__).resolve().parent.parent


def _v1_enabled() -> bool:
    flag = os.getenv("SULCUS_ENABLE_V1")
    if flag is not None:
        return flag.strip().lower() in {"1", "true", "yes"}
    return importlib.util.find_spec("torch") is not None


mimetypes.add_type("application/manifest+json", ".webmanifest")

# Vite content-hashes everything under assets/, so it can be cached for a year. The page shell and the
# service worker must be revalidated on every visit, or a deploy would not reach returning users.
IMMUTABLE = "public, max-age=31536000, immutable"
REVALIDATE = "no-cache"
SHORT = "public, max-age=3600"


def cache_policy(path: str) -> str:
    path = path.replace("\\", "/").lstrip("/")  # StaticFiles hands over an OS path ("assets\\x.js", "." for the root)
    if path == ".":
        path = ""
    if path.startswith("assets/"):
        return IMMUTABLE
    if path in ("", "index.html", "sw.js", "manifest.webmanifest") or path.endswith(".html"):
        return REVALIDATE
    return SHORT


class SPAStaticFiles(StaticFiles):
    """Serves index.html for unknown paths so client-side routes survive a reload, with cache headers."""

    async def get_response(self, path, scope):
        try:
            response = await super().get_response(path, scope)
            policy = cache_policy(path)
        except StarletteHTTPException as exc:
            request_path = scope.get("path", "")
            if exc.status_code == 404 and request_path.startswith(("/api/", "/health")):
                return JSONResponse({"detail": "Not Found"}, status_code=404)
            # A chunk from an older deploy must 404, not come back as HTML that the browser then fails to parse.
            if exc.status_code == 404 and request_path.startswith("/assets/"):
                return JSONResponse({"detail": "Not Found"}, status_code=404, headers={"Cache-Control": REVALIDATE})
            if exc.status_code == 404:
                response = await super().get_response("index.html", scope)
                policy = REVALIDATE
            else:
                raise
        response.headers["Cache-Control"] = policy
        return response


app = FastAPI(
    title="Sulcus: brain tumour MRI research prototype",
    description="2D slice classification + segmentation with calibrated uncertainty. Research use only.",
    version=APP_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",") if o],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Evidence and explorer JSON compress well; PNGs and data URIs are skipped below the size floor or barely shrink.
app.add_middleware(GZipMiddleware, minimum_size=2048)

app.include_router(health_router)
app.include_router(v2_router)

if _v1_enabled():
    from api.routes.predict import router as predict_router

    app.include_router(predict_router)
    legacy_dir = ROOT / "frontend"
    if legacy_dir.is_dir():
        app.mount("/legacy", StaticFiles(directory=legacy_dir, html=True), name="legacy-frontend")

web_dist = Path(os.getenv("WEB_DIST_DIR", str(ROOT / "web" / "dist")))
if web_dist.is_dir() and (web_dist / "index.html").is_file():
    app.mount("/", SPAStaticFiles(directory=web_dist, html=True), name="web")
elif _v1_enabled() and (ROOT / "frontend").is_dir():
    # No built web/ yet: keep the legacy UI at / so local development still has a front page.
    app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
