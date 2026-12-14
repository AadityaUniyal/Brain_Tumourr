"""Record the product walkthrough video from the running app: real pages, real model, nothing mocked.

  python scripts/record_product_video.py --url http://localhost:8001

Writes web/public/video/sulcus-tour.webm and sulcus-tour.jpg (poster), and web/src/lib/tourChapters.ts: the captions
with their start times, which the landing page shows as a transcript that seeks the video. The captions are also drawn
into the video, so it needs no subtitle track.

Chromium's screencast frames are resampled to a constant 30 fps and encoded as VP9 WebM with the ffmpeg build that
Playwright installs (python -m playwright install chromium), so no other tools are needed. Captions, a pointer and a
"files uploaded" counter are drawn over the page while recording. The counter is fed by the browser's own network
events: it counts every request that carries a file (multipart, image or binary body).
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import io
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from playwright.async_api import Page, async_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "public" / "video"
CHAPTERS = ROOT / "web" / "src" / "lib" / "tourChapters.ts"
W, H, SCALE, FPS = 1280, 720, 1.5, 30
SAMPLE = "glioma_sample.png"

OVERLAY_CSS = """
#rec-ov { position: fixed; inset: 0; pointer-events: none; z-index: 2147483647; font-family: var(--font-sans); }
#rec-cap { position: absolute; left: 50%; bottom: 34px; transform: translate(-50%, 8px); width: max-content; max-width: 860px;
  display: flex; flex-direction: column; gap: 4px; align-items: center; text-align: center; padding: 14px 26px 16px;
  border-radius: 16px; background: rgba(8, 8, 7, 0.86); border: 1px solid rgba(215, 255, 94, 0.28);
  box-shadow: 0 18px 50px rgba(0, 0, 0, 0.55); backdrop-filter: blur(10px); opacity: 0;
  transition: opacity 320ms ease, transform 320ms ease; }
#rec-cap.on { opacity: 1; transform: translate(-50%, 0); }
#rec-cap-k { font: 600 12px/1 var(--font-mono); letter-spacing: 0.16em; text-transform: uppercase; color: #d7ff5e; }
#rec-cap-t { font: 500 25px/1.3 var(--font-sans); color: #f4f1e8; letter-spacing: -0.01em; }
#rec-net { position: absolute; right: 18px; bottom: 40px; display: flex; align-items: center; gap: 10px; padding: 8px 12px;
  border-radius: 999px; background: rgba(8, 8, 7, 0.86); border: 1px solid rgba(255, 255, 255, 0.14);
  font: 500 12px/1 var(--font-mono); color: #cfcabe; letter-spacing: 0.06em; text-transform: uppercase; }
#rec-net i { width: 8px; height: 8px; border-radius: 50%; background: #d7ff5e; box-shadow: 0 0 10px #d7ff5e; }
#rec-net b { font: 700 15px/1 var(--font-mono); color: #d7ff5e; min-width: 1ch; text-align: right; }
#rec-net.bad b { color: #ff6b6b; }
#rec-cur { position: absolute; left: 0; top: 0; width: 26px; height: 26px; transform: translate(1100px, 640px);
  transition: transform 700ms cubic-bezier(0.2, 0.7, 0.2, 1); filter: drop-shadow(0 2px 4px rgba(0, 0, 0, 0.6)); }
#rec-cur .ring { position: absolute; left: -14px; top: -14px; width: 28px; height: 28px; border-radius: 50%;
  border: 2px solid #d7ff5e; opacity: 0; transform: scale(0.4); }
#rec-cur .ring.go { animation: rec-ring 520ms ease-out; }
@keyframes rec-ring { 0% { opacity: 0.95; transform: scale(0.4); } 100% { opacity: 0; transform: scale(1.9); } }
#rec-drag { position: absolute; left: 0; top: 0; display: flex; align-items: center; gap: 10px; padding: 8px 12px 8px 8px;
  border-radius: 12px; background: rgba(20, 20, 18, 0.95); border: 1px solid rgba(215, 255, 94, 0.45);
  font: 500 14px/1 var(--font-mono); color: #ece8de; opacity: 0; transform: translate(1080px, 600px);
  transition: transform 1100ms cubic-bezier(0.25, 0.7, 0.2, 1), opacity 240ms ease; }
#rec-drag img { width: 44px; height: 44px; border-radius: 8px; object-fit: cover; }
#rec-end { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 18px; background: radial-gradient(900px 500px at 50% 30%, rgba(215, 255, 94, 0.10), transparent 70%), #0a0a09;
  opacity: 0; transition: opacity 600ms ease; text-align: center; }
#rec-end.on { opacity: 1; }
#rec-end h1 { font: 400 92px/1 var(--font-display); color: #ece8de; margin: 0; letter-spacing: -0.02em; }
#rec-end p { margin: 0; font: 400 24px/1.4 var(--font-sans); color: #a29e94; }
#rec-end .k { font: 600 13px/1 var(--font-mono); letter-spacing: 0.18em; color: #d7ff5e; text-transform: uppercase; }
"""

OVERLAY_JS = """([css, sample]) => {
  if (document.getElementById('rec-ov')) return;
  const st = document.createElement('style');
  st.textContent = css;
  document.head.appendChild(st);
  const ov = document.createElement('div');
  ov.id = 'rec-ov';
  ov.innerHTML = `
    <div id="rec-cap"><span id="rec-cap-k"></span><span id="rec-cap-t"></span></div>
    <div id="rec-net"><i></i><span>Files uploaded</span><b id="rec-net-n">0</b></div>
    <div id="rec-drag"><img alt="" src="/samples/${sample}"><span>${sample}</span></div>
    <div id="rec-cur"><svg width="26" height="26" viewBox="0 0 26 26"><path d="M3 2l18 9.5-7.6 2.1L10 21z"
      fill="#f4f1e8" stroke="#0a0a09" stroke-width="1.6" stroke-linejoin="round"/></svg><span class="ring"></span></div>
    <div id="rec-end"><span class="k">Research prototype · not for clinical use</span><h1>Sulcus</h1>
      <p>Runs in your browser. Says when it is not sure.</p>
      <p>Evaluated on 474 held-out test slices from 35 patients.</p></div>`;
  document.body.appendChild(ov);
}"""


class Recorder:
    def __init__(self, page: Page):
        self.page = page
        self.frames: list[tuple[float, bytes]] = []
        self.cues: list[tuple[float, str, str]] = []
        self.marks: dict[str, float] = {}
        self.uploads = 0
        self.cdp = None

    async def start(self):
        import base64

        self.cdp = await self.page.context.new_cdp_session(self.page)

        def on_frame(ev):
            self.frames.append((time.monotonic(), base64.b64decode(ev["data"])))
            asyncio.ensure_future(self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]}))

        self.cdp.on("Page.screencastFrame", on_frame)
        await self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": int(W * SCALE),
                                                     "maxHeight": int(H * SCALE), "everyNthFrame": 1})

        def on_request(req):
            ctype = (req.headers.get("content-type") or "").lower()
            body = req.post_data_buffer
            if body and (ctype.startswith(("multipart/", "image/", "application/octet-stream", "application/dicom"))):
                self.uploads += 1
                asyncio.ensure_future(self.page.evaluate(
                    "n => { const e = document.getElementById('rec-net'); if (!e) return;"
                    " e.classList.add('bad'); document.getElementById('rec-net-n').textContent = n; }", self.uploads))

        self.page.on("request", on_request)

    async def stop(self):
        await self.cdp.send("Page.stopScreencast")
        self.marks["end"] = time.monotonic()

    async def overlay(self):
        await self.page.evaluate(OVERLAY_JS, [OVERLAY_CSS, SAMPLE])

    async def caption(self, kicker: str, text: str, hold: float = 0.0):
        await self.page.evaluate(
            """([k, t]) => { const c = document.getElementById('rec-cap'); c.classList.remove('on');
               setTimeout(() => { document.getElementById('rec-cap-k').textContent = k;
                 document.getElementById('rec-cap-t').textContent = t; c.classList.add('on'); }, 260); }""",
            [kicker, text])
        self.cues.append((time.monotonic() + 0.26, kicker, text))
        await asyncio.sleep(hold)

    async def hide_caption(self):
        await self.page.evaluate("() => document.getElementById('rec-cap').classList.remove('on')")
        self.cues.append((time.monotonic(), "", ""))

    async def point(self, x: float, y: float, ms: int = 700):
        await self.page.evaluate(
            """([x, y, ms]) => { const c = document.getElementById('rec-cur');
               c.style.transitionDuration = ms + 'ms'; c.style.transform = `translate(${x}px, ${y}px)`; }""", [x, y, ms])
        await asyncio.sleep(ms / 1000 + 0.05)

    async def click(self, locator, ms: int = 700, pause: float = 0.25):
        await locator.scroll_into_view_if_needed()
        box = await locator.bounding_box()
        await self.point(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, ms)
        await self.page.evaluate(
            "() => { const r = document.querySelector('#rec-cur .ring'); r.classList.remove('go');"
            " void r.offsetWidth; r.classList.add('go'); }")
        await asyncio.sleep(pause)
        await locator.click()

    async def scroll(self, dy: float, seconds: float):
        """Scroll by dy pixels over the given time with an ease-in-out, animated in the page (one frame per step)."""
        await self.page.evaluate(
            """([dy, ms]) => new Promise((done) => {
                 const y0 = scrollY, t0 = performance.now();
                 const step = (now) => {
                   const t = Math.min(1, (now - t0) / ms), e = t * t * (3 - 2 * t);
                   window.scrollTo({ top: y0 + dy * e, behavior: 'instant' });
                   t < 1 ? requestAnimationFrame(step) : done();
                 };
                 requestAnimationFrame(step);
               })""", [dy, seconds * 1000])


async def tour(r: Recorder, base: str):
    page = r.page
    # Load the on-device engine first (the one-time model download is said in a caption, not shown), then open the
    # landing page in the same tab so the loaded engine is kept.
    await page.goto(base + "/slice?blank", wait_until="networkidle")
    await page.get_by_role("button", name="Download now").click()
    await page.wait_for_selector("text=Ready · int8", timeout=180000)
    await page.locator("header a[href='/']").first.click()  # the logo: client-side navigation keeps the engine
    await page.wait_for_selector(".seq__stamp", state="attached", timeout=60000)  # the held-out slice has run
    await asyncio.sleep(1.0)
    await r.overlay()
    await r.start()
    await r.caption("Sulcus", "A brain tumour MRI model that says when it is not sure.", 2.6)

    # Drop a slice on the landing page: it runs in this browser.
    await r.caption("Private by design", "Drop in a slice. It runs in your browser; the file is never uploaded.", 0.8)
    await page.evaluate(
        """async (name) => {
             const blob = await (await fetch('/samples/' + name)).blob();
             const dt = new DataTransfer();
             dt.items.add(new File([blob], name, { type: 'image/png' }));
             window.__recDt = dt;
             const d = document.getElementById('rec-drag'); d.style.opacity = '1';
             requestAnimationFrame(() => { d.style.transform = 'translate(560px, 330px)'; });
             window.dispatchEvent(new DragEvent('dragenter', { dataTransfer: dt, bubbles: true }));
           }""", SAMPLE)
    await r.point(600, 340, 1100)
    await asyncio.sleep(0.5)
    await page.evaluate(
        """() => { document.body.dispatchEvent(new DragEvent('drop', { dataTransfer: window.__recDt, bubbles: true,
                     cancelable: true }));
                   const d = document.getElementById('rec-drag'); d.style.opacity = '0'; }""")
    await page.wait_for_selector("text=INT8 · THIS DEVICE", timeout=120000)
    await asyncio.sleep(0.3)

    # Scroll through the sequence on the dropped scan (its own titles name each step).
    seq = await page.evaluate(
        "() => { const s = document.querySelector('.seq'); return s.offsetTop + s.offsetHeight - innerHeight; }")
    await r.caption("On this device",
                    "The model downloads once (int8, about 20 MB). After that, each slice runs in well under a second.", 0.2)
    await r.point(W - 120, H / 2, 400)
    await r.scroll(seq * 0.62, 5.2)
    await r.caption("Answer or hand over", "It answers only when the evidence is strong enough.", 0.2)
    await r.scroll(seq * 0.38 + 4, 2.6)
    await asyncio.sleep(2.0)
    await r.hide_caption()
    await r.point(W + 40, H - 60, 300)  # out of the poster frame
    await asyncio.sleep(0.5)
    r.marks["poster"] = time.monotonic()
    await asyncio.sleep(0.3)

    # The workbench, and a scan that should be refused.
    await r.hide_caption()
    await r.click(page.get_by_role("navigation", name="Main").get_by_role("link", name="Slice analysis"))
    await page.wait_for_selector(".provenance", timeout=60000)
    await asyncio.sleep(0.4)
    await r.caption("The workbench", "Any slice, with the outline and its measurements.", 2.6)
    await r.hide_caption()
    await r.click(page.get_by_role("button", name="Corrupted", exact=True))
    await page.wait_for_selector("text=No prediction offered", timeout=60000)
    await asyncio.sleep(0.6)
    await r.caption("When the input looks wrong", "It declines to answer, and says why.", 3.2)

    # History on this device and the printable report.
    await r.hide_caption()
    await r.click(page.get_by_role("navigation", name="Main").get_by_role("link", name="History"))
    await page.wait_for_selector("h1:has-text('History')", timeout=30000)
    await asyncio.sleep(0.5)
    await r.caption("Kept in this browser", "Your analyses stay on this device. Erase them any time.", 2.2)
    await r.click(page.get_by_role("list", name="Saved analyses").get_by_role("link").first)
    await page.wait_for_selector("h1.history-title", timeout=30000)
    await asyncio.sleep(0.8)
    await r.click(page.get_by_role("link", name="Printable report"))
    await page.wait_for_selector(".rpt figure img", timeout=30000)
    await asyncio.sleep(0.4)
    await r.caption("Report", "A one-page report with the decision, its reasons and its limits.", 3.0)

    await r.hide_caption()
    await page.evaluate("() => document.getElementById('rec-end').classList.add('on')")
    await page.evaluate("() => { document.getElementById('rec-cur').style.opacity = '0';"
                        " document.getElementById('rec-net').style.opacity = '0'; }")
    await asyncio.sleep(3.6)
    await r.stop()


def resample(frames: list[tuple[float, bytes]], t0: float, t1: float) -> list[bytes]:
    out, j = [], 0
    for k in range(int((t1 - t0) * FPS)):
        t = t0 + k / FPS
        while j + 1 < len(frames) and frames[j + 1][0] <= t:
            j += 1
        out.append(frames[j][1])
    return out


def find_ffmpeg(explicit: str | None) -> str:
    if explicit:
        return explicit
    home = os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or (
        Path(os.environ.get("LOCALAPPDATA", "")) / "ms-playwright" if os.name == "nt" else Path.home() / ".cache" / "ms-playwright")
    found = sorted(glob.glob(str(Path(home) / "ffmpeg-*" / "ffmpeg*")))
    exe = [f for f in found if not f.endswith((".txt", ".1"))]
    return exe[-1] if exe else (shutil.which("ffmpeg") or "ffmpeg")


def write_outputs(r: Recorder, ffmpeg: str, crf: int, out: Path, chapters: Path) -> None:
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    t0, t1 = r.frames[0][0], r.marks["end"]
    frames = resample(r.frames, t0, t1)
    webm = out / "sulcus-tour.webm"
    stream = out / "sulcus-tour.frames.mjpeg"  # kept only if encoding fails
    stream.write_bytes(b"".join(frames))
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg",
           "-i", str(stream), "-vf", f"scale={int(W * SCALE)}:{int(H * SCALE)}:flags=lanczos,format=yuv420p",
           "-c:v", "libvpx-vp9", "-crf", str(crf), "-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "2",
           "-g", str(FPS * 5), "-an", str(webm)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sizes = sorted({Image.open(io.BytesIO(f[1])).size for f in r.frames} if len(r.frames) < 5000 else set())
        raise SystemExit(f"ffmpeg failed ({res.returncode}): {res.stderr.strip()[-800:]}\nframe sizes: {sizes}\n"
                         f"frames kept in {stream}")
    stream.unlink()

    poster_t = r.marks.get("poster", t0)
    k = min(len(frames) - 1, int((poster_t - t0) * FPS))
    Image.open(io.BytesIO(frames[k])).convert("RGB").resize((W, H), Image.LANCZOS).save(
        out / "sulcus-tour.jpg", quality=82, optimize=True, progressive=True)

    # A chapter starts when its caption is asked for, a moment before it has faded in.
    items = [{"t": round(max(0.0, t - 0.26 - t0), 1), "kicker": kicker, "text": text} for t, kicker, text in r.cues if text]
    tour = {"src": "/video/sulcus-tour.webm", "poster": "/video/sulcus-tour.jpg", "duration": round(len(frames) / FPS, 1),
            "chapters": items}
    chapters.write_text("// Generated by scripts/record_product_video.py from the recording it describes. Do not edit by hand.\n"
                        f"export const TOUR = {json.dumps(tour, indent=2, ensure_ascii=False)} as const;\n", encoding="utf-8")
    for c in items:
        print(f"  {c['t']:5.1f} s  {c['kicker']}: {c['text']}")
    print(f"{webm.name}: {len(frames) / FPS:.1f} s, {webm.stat().st_size / 1e6:.2f} MB; "
          f"poster at {k / FPS:.1f} s; files uploaded during the recording: {r.uploads}")


async def main_async(args) -> int:
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        ctx = await browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=SCALE,
                                        color_scheme="dark", reduced_motion="no-preference")
        page = await ctx.new_page()
        r = Recorder(page)
        try:
            await tour(r, args.url.rstrip("/"))
        except Exception:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(Path(args.out) / "failed-step.png"))
            raise
        finally:
            await browser.close()
    write_outputs(r, find_ffmpeg(args.ffmpeg), args.crf, Path(args.out), Path(args.chapters))
    return 0 if r.uploads == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--chapters", default=str(CHAPTERS), help="TypeScript module with the caption times")
    ap.add_argument("--crf", type=int, default=36, help="VP9 quality, lower is better and larger")
    ap.add_argument("--ffmpeg", help="ffmpeg with libvpx-vp9 (default: the one Playwright installs)")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
