"""Security headers, pre-compressed model files, and per-client rate limiting."""
import gzip

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from api import ratelimit
from api.app import SPAStaticFiles, app
from api.ratelimit import SlidingWindowLimiter, client_ip


def test_app_responses_carry_security_headers():
    r = TestClient(app).get("/health")
    h = r.headers
    assert h["x-content-type-options"] == "nosniff"
    assert h["referrer-policy"] == "no-referrer"
    assert "max-age=31536000" in h["strict-transport-security"]
    assert "camera=()" in h["permissions-policy"]
    csp = h["content-security-policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp and "object-src 'none'" in csp
    assert "'unsafe-eval'" not in csp.replace("'wasm-unsafe-eval'", "")
    # Cross-origin isolation, for the multi-threaded on-device model.
    assert h["cross-origin-opener-policy"] == "same-origin"
    assert h["cross-origin-embedder-policy"] == "require-corp"


def test_api_docs_page_is_not_isolated_so_swagger_can_load():
    h = TestClient(app).get("/docs").headers
    assert "cross-origin-embedder-policy" not in h
    assert "content-security-policy" not in h
    assert h["x-content-type-options"] == "nosniff"


def _static(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html>")
    (tmp_path / "model").mkdir()
    raw = bytes(range(256)) * 400
    (tmp_path / "model" / "m.onnx").write_bytes(raw)
    (tmp_path / "model" / "m.onnx.gz").write_bytes(gzip.compress(raw))
    a = FastAPI()
    a.mount("/", SPAStaticFiles(directory=tmp_path, html=True), name="web")
    return TestClient(a), raw


def test_precompressed_copy_is_served_to_gzip_clients(tmp_path):
    c, raw = _static(tmp_path)
    r = c.get("/model/m.onnx", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200
    assert r.headers["content-encoding"] == "gzip"
    assert r.headers["vary"] == "Accept-Encoding"
    assert r.content == raw  # the client decompresses it back to the original bytes


def test_plain_copy_without_gzip(tmp_path):
    c, raw = _static(tmp_path)
    r = c.get("/model/m.onnx", headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in r.headers
    assert r.content == raw


def test_limiter_allows_up_to_the_limit_then_reports_wait():
    lim = SlidingWindowLimiter(limit=2, window_s=60)
    assert lim.hit("a", now=0) is None
    assert lim.hit("a", now=1) is None
    assert lim.hit("a", now=2) == 58
    assert lim.hit("b", now=2) is None  # per client
    assert lim.hit("a", now=60.5) is None  # the first hit has left the window


def test_limiter_forgets_old_clients_beyond_its_capacity():
    lim = SlidingWindowLimiter(limit=1, window_s=60, max_keys=3)
    for i in range(10):
        lim.hit(f"c{i}", now=i)
    assert len(lim._hits) == 3


def _req(headers, host="10.0.0.1"):
    return Request({"type": "http", "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()], "client": (host, 1)})


def test_client_ip_uses_the_entry_the_ingress_appended():
    assert client_ip(_req({})) == "10.0.0.1"
    assert client_ip(_req({"X-Forwarded-For": "203.0.113.9"})) == "203.0.113.9"
    # A client-supplied value comes first; the ingress appends the real address last.
    assert client_ip(_req({"X-Forwarded-For": "1.2.3.4, 203.0.113.9"})) == "203.0.113.9"


def test_inference_routes_return_429_with_retry_after(monkeypatch):
    monkeypatch.setattr(ratelimit, "ANALYSIS_LIMITER", SlidingWindowLimiter(limit=2, window_s=60))
    c = TestClient(app)
    hdr = {"X-Forwarded-For": "198.51.100.7"}
    codes = [c.post("/api/v2/explorer/0/analyze", headers=hdr).status_code for _ in range(3)]
    assert 429 not in codes[:2]
    assert codes[2] == 429
    r = c.post("/api/v2/explorer/0/analyze", headers=hdr)
    assert int(r.headers["retry-after"]) >= 1
    # Another client is unaffected.
    assert c.post("/api/v2/explorer/0/analyze", headers={"X-Forwarded-For": "198.51.100.8"}).status_code != 429
