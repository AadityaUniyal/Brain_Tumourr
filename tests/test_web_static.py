"""The built web app is served with cache headers that let returning users pick up a deploy at once."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.app import IMMUTABLE, REVALIDATE, SPAStaticFiles


def _client(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log(1)")
    (tmp_path / "index.html").write_text("<!doctype html><title>t</title>")
    (tmp_path / "sw.js").write_text("self.addEventListener('fetch', () => {})")
    (tmp_path / "manifest.webmanifest").write_text('{"name": "Sulcus"}')
    (tmp_path / "samples").mkdir()
    (tmp_path / "samples" / "a.png").write_bytes(b"\x89PNG")
    app = FastAPI()
    app.mount("/", SPAStaticFiles(directory=tmp_path, html=True), name="web")
    return TestClient(app)


def test_hashed_assets_cache_for_a_year(tmp_path):
    r = _client(tmp_path).get("/assets/index-abc123.js")
    assert r.status_code == 200
    assert r.headers["cache-control"] == IMMUTABLE


def test_shell_and_service_worker_revalidate(tmp_path):
    c = _client(tmp_path)
    for path in ("/", "/sw.js", "/slice", "/explorer/some-case"):
        r = c.get(path)
        assert r.status_code == 200, path
        assert r.headers["cache-control"] == REVALIDATE, path


def test_manifest_served_as_web_manifest(tmp_path):
    r = _client(tmp_path).get("/manifest.webmanifest")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/manifest+json")
    assert r.headers["cache-control"] == REVALIDATE


def test_samples_cache_briefly(tmp_path):
    r = _client(tmp_path).get("/samples/a.png")
    assert r.headers["cache-control"] == "public, max-age=3600"


def test_missing_chunk_is_404_not_html(tmp_path):
    r = _client(tmp_path).get("/assets/index-old999.js")
    assert r.status_code == 404
    assert "html" not in r.headers["content-type"]
