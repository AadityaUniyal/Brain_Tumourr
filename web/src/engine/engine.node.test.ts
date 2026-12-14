/**
 * The on-device engine against the Python service. The fixtures hold the fp32 network's raw outputs for two test
 * slices and the server's result for them (scripts/build_browser_model.py --fixtures), so these tests check the
 * TypeScript post-processing alone: calibration, conformal set, OOD, mask, RANO. Network quantisation is measured
 * separately (reports/metrics/on_device_int8.json).
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { SliceAnalysis } from '../api/types';
import { analyse, minMax, parseBundle, resizeArea, rgbaToGray, type BundleMeta } from './core';
import { convexHull, minAreaRect, minAreaRectOfLargestComponent } from './rano';

// Everything these tests read is committed: the calibration bundle in __fixtures__ is the one the server results
// were produced with, so the tests run in CI, where the model files (built only inside the image) do not exist.
const FIX = resolve(__dirname, '__fixtures__');

function f16(buf: Buffer): Float32Array {
  const u = new Uint16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) {
    const h = u[i];
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x3ff;
    out[i] = e === 0 ? s * 2 ** -14 * (m / 1024) : e === 31 ? (m ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + m / 1024);
  }
  return out;
}

describe('preprocessing matches the server', () => {
  it('converts RGB to grey like Pillow', () => {
    const rgba = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 120, 120, 120, 255, 13, 200, 77, 255]);
    // Pillow: Image.new('RGB', ...).convert('L') gives 76, 150, 29, 120, 130 for these pixels (checked).
    expect(Array.from(rgbaToGray(rgba, 5, 1))).toEqual([76, 150, 29, 120, 130]);
  });

  it('min-max normalises, and a flat image becomes zeros', () => {
    expect(Array.from(minMax(new Float32Array([2, 4, 6])))).toEqual([0, 0.5, 1]);
    expect(Array.from(minMax(new Float32Array([3, 3])))).toEqual([0, 0]);
  });

  it('resizes like cv2.resize(INTER_AREA): shrinking, enlarging and mixed', () => {
    const all = f16(readFileSync(resolve(FIX, 'resize_area.bin')));
    const sizes: [number, number][] = [[512, 512], [320, 300], [200, 180], [300, 200]];
    sizes.forEach(([w, h], k) => {
      const src = new Float32Array(w * h);
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) src[y * w + x] = ((x * 7 + y * 13) % 97) / 97 + 0.3 * Math.sin(x * 0.05) * Math.cos(y * 0.07);
      const ours = resizeArea(src, w, h, 256, 256);
      const cv = all.subarray(k * 65536, (k + 1) * 65536);
      let worst = 0;
      for (let i = 0; i < ours.length; i++) worst = Math.max(worst, Math.abs(ours[i] - cv[i]));
      expect(worst, `${w}x${h}`).toBeLessThan(2e-3); // float16 storage step near 1.0 is ~1e-3
    });
  });
});

describe('RANO geometry', () => {
  it('finds the minimum-area rectangle of a rotated bar', () => {
    const pts: [number, number][] = [];
    for (let t = 0; t <= 40; t++) for (let s = 0; s <= 6; s++) pts.push([10 + t * 0.6 - s * 0.8, 10 + t * 0.8 + s * 0.6]);
    const box = minAreaRect(convexHull(pts))!;
    const side = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const sides = [side(box[0], box[1]), side(box[1], box[2])].sort((a, b) => b - a);
    expect(sides[0]).toBeCloseTo(40, 5);
    expect(sides[1]).toBeCloseTo(6, 5);
  });

  it('measures only the largest lesion', () => {
    const w = 64;
    const mask = new Uint8Array(w * w);
    for (let y = 10; y < 20; y++) for (let x = 5; x < 45; x++) mask[y * w + x] = 255; // 40 x 10
    for (let y = 40; y < 43; y++) for (let x = 40; x < 43; x++) mask[y * w + x] = 255; // small speck
    const r = minAreaRectOfLargestComponent(mask, w, w)!;
    expect(r.major).toBeCloseTo(39, 5); // pixel centres: 40 pixels span 39 px, as cv2.minAreaRect reports
    expect(r.minor).toBeCloseTo(9, 5);
  });
});

interface Fixture {
  name: string;
  id: number;
  native_size: [number, number];
  server: Omit<SliceAnalysis, 'images'>;
}

describe('post-processing matches the Python service on test slices', () => {
  const meta = JSON.parse(readFileSync(resolve(FIX, 'slice_bundle.json'), 'utf8')) as BundleMeta;
  const bin = readFileSync(resolve(FIX, 'slice_bundle.bin'));
  const bundle = parseBundle(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
  const fixtures = JSON.parse(readFileSync(resolve(FIX, 'index.json'), 'utf8')) as Fixture[];

  it.each(fixtures.map((f) => [f.name, f] as const))('%s', (_, fx) => {
    const raw = readFileSync(resolve(FIX, `${fx.name}.bin`));
    const all = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    const n = 256 * 256;
    const out = {
      logits: all.subarray(0, 3),
      segLogits: all.subarray(3, 3 + n),
      embeddings: all.subarray(3 + n, 3 + n + 512),
      lastConv: all.subarray(3 + n + 512),
    };
    const [w, h] = fx.native_size;
    const { result } = analyse(out, new Float32Array(n), bundle, { nativeW: w, nativeH: h, pixelSpacingMm: 0.8, sliceThicknessMm: 3 });
    const s = fx.server;

    expect(result.prediction.label).toBe(s.prediction.label);
    expect(result.prediction.conformal_set).toEqual(s.prediction.conformal_set);
    for (const [k, v] of Object.entries(s.prediction.probabilities)) expect(result.prediction.probabilities[k]).toBeCloseTo(v, 3);
    expect(result.decision.accepted).toBe(s.decision.accepted);
    expect(result.decision.reasons).toEqual(s.decision.reasons);
    expect(result.decision.ood.is_ood).toBe(s.decision.ood.is_ood);
    expect(Math.abs(result.decision.ood.score - s.decision.ood.score) / s.decision.ood.score).toBeLessThan(1e-3);
    expect(result.decision.ood.energy).toBeCloseTo(s.decision.ood.energy, 3);
    expect(result.measurements.area_mm2).toBeCloseTo(s.measurements.area_mm2, 1);
    expect(result.measurements.model_grid_spacing_mm).toBeCloseTo(s.measurements.model_grid_spacing_mm!, 4);

    const a = result.measurements.rano;
    const b = s.measurements.rano;
    expect(!!a).toBe(!!b);
    if (a && b) {
      expect(a.major_mm).toBeCloseTo(b.major_mm, 1);
      expect(a.minor_mm).toBeCloseTo(b.minor_mm, 1);
      const len = (l: [number, number][]) => Math.hypot(l[0][0] - l[1][0], l[0][1] - l[1][1]);
      expect(len(a.major_line)).toBeCloseTo(len(b.major_line), 1);
      const mid = (l: [number, number][]) => [(l[0][0] + l[1][0]) / 2, (l[0][1] + l[1][1]) / 2];
      expect(mid(a.major_line)[0]).toBeCloseTo(mid(b.major_line)[0], 1);
      expect(mid(a.major_line)[1]).toBeCloseTo(mid(b.major_line)[1], 1);
    }
  });
});
