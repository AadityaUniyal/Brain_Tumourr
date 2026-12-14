/// <reference lib="webworker" />
/**
 * On-device analysis, off the main thread. The scan is decoded, run through the int8 network (onnxruntime-web,
 * WebAssembly) and post-processed here; nothing about it is sent anywhere.
 */
import * as ort from 'onnxruntime-web/wasm';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
// The runtime's loader as a separate file (vite.config resolves onnxruntime-web to its non-bundled build): its
// helper threads start from this file, not from this worker.
import glueUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import type { SliceAnalysis } from '../api/types';
import { analyse, minMax, parseBundle, resizeArea, rgbaToGray, toModelInput, type Bundle, type BundleMeta } from './core';
import type { EngineInfo, FromWorker, ToWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

const WASM_BYTES_ESTIMATE = 14_850_000;
let ready: Promise<{ session: ort.InferenceSession; bundle: Bundle; info: EngineInfo }> | null = null;

const post = (m: FromWorker) => self.postMessage(m);

async function download(url: string, onBytes: (n: number) => void): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`Could not download ${url.split('?')[0]} (${res.status})`);
  const reader = res.body.getReader();
  const parts: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    size += value.byteLength;
    onBytes(value.byteLength);
  }
  const out = new Uint8Array(size);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.byteLength;
  }
  return out.buffer;
}

async function sha256(buf: ArrayBuffer): Promise<string> {
  const d = new Uint8Array(await crypto.subtle.digest('SHA-256', buf));
  return Array.from(d, (b) => b.toString(16).padStart(2, '0')).join('');
}

function load() {
  if (ready) return ready;
  ready = (async () => {
    const t0 = performance.now();
    const metaRes = await fetch('/model/slice_bundle.json', { cache: 'no-cache' });
    if (!metaRes.ok) throw new Error('The on-device model is not available on this server.');
    const meta = (await metaRes.json()) as BundleMeta;
    const total = meta.model_bytes + meta.bin_bytes + WASM_BYTES_ESTIMATE;
    let loaded = 0;
    const tick = (n: number) => {
      loaded += n;
      post({ type: 'progress', loaded: Math.min(loaded, total), total });
    };
    const v = (s: string) => s.slice(0, 12);
    const [model, bin, wasm] = await Promise.all([
      download(`/model/${meta.model_file}?v=${v(meta.model_sha256)}`, tick),
      download(`/model/${meta.bin_file}?v=${v(meta.bin_sha256)}`, tick),
      download(wasmUrl, tick),
    ]);
    // A corrupted download or a stale cached copy must not produce results that look valid.
    const [ms, bs] = await Promise.all([sha256(model), sha256(bin)]);
    if (ms !== meta.model_sha256 || bs !== meta.bin_sha256) throw new Error('The downloaded model failed its integrity check. Reload to try again.');

    const threads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
    ort.env.wasm.wasmBinary = wasm;
    ort.env.wasm.wasmPaths = { mjs: new URL(glueUrl, self.location.href).href };
    ort.env.wasm.numThreads = threads;
    const session = await ort.InferenceSession.create(new Uint8Array(model), {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    const bundle = parseBundle(meta, bin);
    const info: EngineInfo = {
      modelId: `${meta.model_id}-int8`,
      modelSha256: meta.model_sha256,
      calibration: meta.calibration_version ?? '',
      threads,
      loadMs: Math.round(performance.now() - t0),
      bytes: meta.model_bytes + meta.bin_bytes,
    };
    return { session, bundle, info };
  })();
  ready.catch(() => {
    ready = null; // allow a retry after a failed download
  });
  return ready;
}

async function decode(file: Blob): Promise<{ rgba: Uint8ClampedArray; w: number; h: number }> {
  let bmp: ImageBitmap;
  try {
    bmp = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  } catch {
    throw new Error('This image could not be decoded. Use a PNG or JPEG slice, or analyse DICOM / NIfTI on the server.');
  }
  const { width: w, height: h } = bmp;
  if (Math.min(w, h) < 16) throw new Error('Decoded image is empty or too small (need a 2D slice of at least 16x16 pixels).');
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  return { rgba: ctx.getImageData(0, 0, w, h).data, w, h };
}

async function png(gray: Uint8Array, w: number, h: number): Promise<string> {
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(w, h);
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    const v = gray[i]!;
    img.data[j] = v;
    img.data[j + 1] = v;
    img.data[j + 2] = v;
    img.data[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  const bytes = new Uint8Array(await (await c.convertToBlob({ type: 'image/png' })).arrayBuffer());
  let bin = '';
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return `data:image/png;base64,${btoa(bin)}`;
}

async function run(m: Extract<ToWorker, { type: 'analyse' }>) {
  const { session, bundle, info } = await load();
  const t0 = performance.now();
  const { rgba, w, h } = await decode(m.file);
  const [W, H] = bundle.meta.input_size;
  const img01 = resizeArea(minMax(rgbaToGray(rgba, w, h)), w, h, W, H);
  const t1 = performance.now();
  const input = new ort.Tensor('float32', toModelInput(img01, bundle.meta.imagenet_mean, bundle.meta.imagenet_std), [1, 3, H, W]);
  const out = await session.run({ mri_tensor: input });
  const t2 = performance.now();
  const f32 = (k: string) => out[k]!.data as Float32Array;
  const { result, pixels } = analyse(
    { logits: f32('logits'), segLogits: f32('seg_logits'), embeddings: f32('embeddings'), lastConv: f32('last_conv') },
    img01,
    bundle,
    { nativeW: w, nativeH: h, pixelSpacingMm: m.pixelSpacingMm, sliceThicknessMm: m.sliceThicknessMm },
  );
  const [slicePng, maskPng, camPng] = await Promise.all([png(pixels.slice, W, H), png(pixels.mask, W, H), png(pixels.cam, W, H)]);
  const full: SliceAnalysis = { ...result, images: { size: [W, H], slice_png: slicePng, mask_png: maskPng, cam_png: camPng } };
  const t3 = performance.now();
  post({
    type: 'result',
    id: m.id,
    result: full,
    timings: { decodeMs: Math.round(t1 - t0), inferMs: Math.round(t2 - t1), postMs: Math.round(t3 - t2) },
    info,
  });
}

self.onmessage = (e: MessageEvent<ToWorker>) => {
  const m = e.data;
  if (m.type === 'load') {
    load().then(
      ({ info }) => post({ type: 'ready', info }),
      (err: unknown) => post({ type: 'error', message: err instanceof Error ? err.message : String(err) }),
    );
  } else if (m.type === 'analyse') {
    run(m).catch((err: unknown) => post({ type: 'error', id: m.id, message: err instanceof Error ? err.message : String(err) }));
  }
};
