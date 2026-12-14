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
from fastapi.responses import FileResponse, JSONResponse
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
# Module scripts and WebAssembly need exact types (browsers refuse modules served as octet-stream).
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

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


# Large binaries (the WebAssembly runtime, the on-device model) ship with a .gz sibling made at build time.
PRECOMPRESSED = (".wasm", ".onnx", ".bin")


def _accepts_gzip(scope) -> bool:
    for k, v in scope.get("headers", []):
        if k == b"accept-encoding":
            return b"gzip" in v.lower()
    return False


class SPAStaticFiles(StaticFiles):
    """Serves index.html for unknown paths so client-side routes survive a reload, with cache headers, and the
    pre-compressed copy of large binaries when the browser accepts gzip."""

    async def get_response(self, path, scope):
        norm = path.replace("\\", "/")
        if norm.endswith(PRECOMPRESSED) and _accepts_gzip(scope) and self.directory is not None:
            full, stat = self.lookup_path(norm + ".gz")
            if stat is not None and full:
                media = mimetypes.guess_type(norm)[0] or "application/octet-stream"
                return FileResponse(full, media_type=media, headers={
                    "Content-Encoding": "gzip", "Vary": "Accept-Encoding", "Cache-Control": cache_policy(norm),
                })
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


# Content Security Policy for the app's own pages. Everything is self-hosted; 'wasm-unsafe-eval' lets the
# on-device model compile its WebAssembly; inline styles are needed by the charting and viewer code.
CSP = "; ".join([
    "default-src 'self'",
    "script-src 'self' 'wasm-unsafe-eval'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self'",
    "worker-src 'self' blob:",
    "media-src 'self' blob:",
    "manifest-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])
COMMON_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"strict-transport-security", b"max-age=31536000; includeSubDomains"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=(), payment=(), usb=(), interest-cohort=()"),
]
# Cross-origin isolation lets the on-device model use several threads (SharedArrayBuffer). The API docs page loads
# Swagger UI from a CDN, so it is left out.
APP_HEADERS = [
    (b"content-security-policy", CSP.encode()),
    (b"x-frame-options", b"DENY"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-embedder-policy", b"require-corp"),
    (b"cross-origin-resource-policy", b"same-origin"),
]
DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")


class SecurityHeaders:
    """Pure ASGI middleware (no buffering): adds the headers above to every response that does not set its own."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        extra = COMMON_HEADERS + ([] if scope.get("path", "").startswith(DOCS_PATHS) else APP_HEADERS)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {k.lower() for k, _ in headers}
                headers.extend((k, v) for k, v in extra if k not in present)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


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
app.add_middleware(SecurityHeaders)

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
