/**
 * The slice model's pre- and post-processing, ported from src/serving/slice_service.py so the analysis can run on
 * the user's own device. Pure functions over typed arrays: no DOM, no network, tested against the Python service.
 */
import type { Point, SliceAnalysis } from '../api/types';
import { minAreaRectOfLargestComponent } from './rano';

export interface BundleMeta {
  model_id: string;
  model_file: string;
  model_sha256: string;
  model_bytes: number;
  checkpoint_sha256: string;
  calibration_version?: string;
  class_names: string[];
  input_size: [number, number];
  temperature: number;
  q_hat_per_class: number[];
  coverage_target: number;
  ood_threshold: number;
  confidence_threshold: number;
  ln_eps: number;
  imagenet_mean: [number, number, number];
  imagenet_std: [number, number, number];
  bin_file: string;
  bin_bytes: number;
  bin_sha256: string;
  layout: Record<'w1' | 'b1' | 'ln_g' | 'ln_b' | 'w2' | 'ood_means' | 'ood_precision', { offset: number; shape: number[] }>;
}

export interface Bundle {
  meta: BundleMeta;
  w1: Float32Array; // [256, 512]
  b1: Float32Array;
  lnG: Float32Array;
  lnB: Float32Array;
  w2: Float32Array; // [3, 256]
  oodMeans: Float32Array; // [3, 512]
  oodPrecision: Float32Array; // [512, 512]
}

export function parseBundle(meta: BundleMeta, bin: ArrayBuffer): Bundle {
  const all = new Float32Array(bin);
  const take = (k: keyof BundleMeta['layout']) => {
    const { offset, shape } = meta.layout[k];
    return all.subarray(offset, offset + shape.reduce((a, b) => a * b, 1));
  };
  return {
    meta,
    w1: take('w1'),
    b1: take('b1'),
    lnG: take('ln_g'),
    lnB: take('ln_b'),
    w2: take('w2'),
    oodMeans: take('ood_means'),
    oodPrecision: take('ood_precision'),
  };
}

// ------------------------------------------------------------------------------------------------ preprocessing

/** RGBA pixels to 8-bit luma exactly as Pillow's convert("L") does (ITU-R 601-2, fixed point). */
export function rgbaToGray(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) {
    out[i] = (rgba[j]! * 19595 + rgba[j + 1]! * 38470 + rgba[j + 2]! * 7471 + 0x8000) >> 16;
  }
  return out;
}

/** Min-max to [0, 1]; a constant image becomes all zeros (as the server does). */
export function minMax(img: Float32Array): Float32Array {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of img) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const out = new Float32Array(img.length);
  if (!(hi > lo)) return out;
  const s = 1 / (hi - lo);
  for (let i = 0; i < img.length; i++) out[i] = (img[i]! - lo) * s;
  return out;
}

/** Weights of 1-D area resampling: each output cell averages the input cells it covers (OpenCV INTER_AREA). */
function areaWeights(src: number, dst: number): { idx: number[][]; w: number[][] } {
  const scale = src / dst;
  const idx: number[][] = [];
  const w: number[][] = [];
  for (let d = 0; d < dst; d++) {
    const a = d * scale;
    const b = a + scale;
    const ii: number[] = [];
    const ww: number[] = [];
    for (let s = Math.floor(a); s < Math.min(src, Math.ceil(b - 1e-9)); s++) {
      const overlap = Math.min(b, s + 1) - Math.max(a, s);
      if (overlap > 1e-9) {
        ii.push(s);
        ww.push(overlap / scale);
      }
    }
    idx.push(ii);
    w.push(ww);
  }
  return { idx, w };
}

/** Weights of 1-D linear resampling with half-pixel centres, edges clamped (OpenCV INTER_LINEAR). */
function linearWeights(src: number, dst: number): { idx: number[][]; w: number[][] } {
  const scale = src / dst;
  const idx: number[][] = [];
  const w: number[][] = [];
  for (let d = 0; d < dst; d++) {
    let f = (d + 0.5) * scale - 0.5;
    let i0 = Math.floor(f);
    let t = f - i0;
    if (i0 < 0) {
      i0 = 0;
      t = 0;
    }
    if (i0 >= src - 1) {
      i0 = src - 1;
      t = 0;
    }
    f = t;
    idx.push(t > 0 ? [i0, i0 + 1] : [i0]);
    w.push(t > 0 ? [1 - f, f] : [1]);
  }
  return { idx, w };
}

function separable(
  img: Float32Array,
  sw: number,
  sh: number,
  dw: number,
  dh: number,
  wx: { idx: number[][]; w: number[][] },
  wy: { idx: number[][]; w: number[][] },
): Float32Array {
  const tmp = new Float32Array(dw * sh);
  for (let y = 0; y < sh; y++) {
    const row = y * sw;
    for (let x = 0; x < dw; x++) {
      let acc = 0;
      const ii = wx.idx[x]!;
      const ww = wx.w[x]!;
      for (let k = 0; k < ii.length; k++) acc += img[row + ii[k]!]! * ww[k]!;
      tmp[y * dw + x] = acc;
    }
  }
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const ii = wy.idx[y]!;
    const ww = wy.w[y]!;
    for (let x = 0; x < dw; x++) {
      let acc = 0;
      for (let k = 0; k < ii.length; k++) acc += tmp[ii[k]! * dw + x]! * ww[k]!;
      out[y * dw + x] = acc;
    }
  }
  return out;
}

/** OpenCV's INTER_AREA coefficients outside the pure-shrink case (cv::resize generic path): mostly nearest, blended at cell edges. */
function areaGenericWeights(src: number, dst: number): { idx: number[][]; w: number[][] } {
  const scale = src / dst;
  const inv = dst / src;
  const idx: number[][] = [];
  const w: number[][] = [];
  for (let d = 0; d < dst; d++) {
    const sx = Math.floor(d * scale);
    let fx = d + 1 - (sx + 1) * inv;
    fx = fx <= 0 ? 0 : fx - Math.floor(fx);
    const a = Math.min(Math.max(sx, 0), src - 1);
    const b = Math.min(Math.max(sx + 1, 0), src - 1);
    if (fx === 0 || a === b) {
      idx.push([a]);
      w.push([1]);
    } else {
      idx.push([a, b]);
      w.push([1 - fx, fx]);
    }
  }
  return { idx, w };
}

/** Resize like cv2.resize(..., INTER_AREA): true area averaging only when both axes shrink, as OpenCV does. */
export function resizeArea(img: Float32Array, sw: number, sh: number, dw: number, dh: number): Float32Array {
  if (sw === dw && sh === dh) return img.slice();
  if (sw >= dw && sh >= dh) return separable(img, sw, sh, dw, dh, areaWeights(sw, dw), areaWeights(sh, dh));
  return separable(img, sw, sh, dw, dh, areaGenericWeights(sw, dw), areaGenericWeights(sh, dh));
}

export function resizeLinear(img: Float32Array, sw: number, sh: number, dw: number, dh: number): Float32Array {
  return separable(img, sw, sh, dw, dh, linearWeights(sw, dw), linearWeights(sh, dh));
}

/** [0, 1] slice to the network input: grey repeated to 3 channels, ImageNet-normalised, NCHW. */
export function toModelInput(img01: Float32Array, mean: number[], std: number[]): Float32Array {
  const n = img01.length;
  const out = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    const m = mean[c]!;
    const s = std[c]!;
    for (let i = 0; i < n; i++) out[c * n + i] = (img01[i]! - m) / s;
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ calibration

function softmax(z: number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

function logSumExp(z: number[]): number {
  const m = Math.max(...z);
  return m + Math.log(z.reduce((a, v) => a + Math.exp(v - m), 0));
}

/** Squared Mahalanobis distance of the embedding to the nearest class mean (shared precision matrix). */
export function mahalanobis(emb: Float32Array, b: Bundle): number {
  const d = emb.length;
  const classes = b.oodMeans.length / d;
  let best = Infinity;
  const diff = new Float64Array(d);
  for (let c = 0; c < classes; c++) {
    for (let i = 0; i < d; i++) diff[i] = emb[i]! - b.oodMeans[c * d + i]!;
    let total = 0;
    for (let i = 0; i < d; i++) {
      let row = 0;
      const off = i * d;
      for (let j = 0; j < d; j++) row += b.oodPrecision[off + j]! * diff[j]!;
      total += diff[i]! * row;
    }
    if (total < best) best = total;
  }
  return best;
}

// ------------------------------------------------------------------------------------------------ Grad-CAM

/** erf, Abramowitz & Stegun 7.1.26 refined (max error ~1e-7, far below what the 8-bit map can show). */
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return sign * y;
}

/** d logit_cls / d embedding for the MLP head Linear(512,256) -> LayerNorm -> GELU(erf) -> Linear(256,3). */
export function headInputGradient(b: Bundle, emb: Float32Array, cls: number): Float64Array {
  const [hidden = 0, inDim = 0] = b.meta.layout.w1.shape;
  const h = new Float64Array(hidden);
  for (let i = 0; i < hidden; i++) {
    let acc = b.b1[i]!;
    const off = i * inDim;
    for (let j = 0; j < inDim; j++) acc += b.w1[off + j]! * emb[j]!;
    h[i] = acc;
  }
  let mu = 0;
  for (const v of h) mu += v;
  mu /= hidden;
  let varSum = 0;
  for (const v of h) varSum += (v - mu) ** 2;
  const sigma = Math.sqrt(varSum / hidden + b.meta.ln_eps);
  const xhat = new Float64Array(hidden);
  const v = new Float64Array(hidden);
  for (let i = 0; i < hidden; i++) {
    const xh = (h[i]! - mu) / sigma;
    xhat[i] = xh;
    const y = b.lnG[i]! * xh + b.lnB[i]!;
    const geluPrime = 0.5 * (1 + erf(y / Math.SQRT2)) + (y / Math.sqrt(2 * Math.PI)) * Math.exp(-0.5 * y * y);
    v[i] = b.w2[cls * hidden + i]! * geluPrime * b.lnG[i]!;
  }
  let vMean = 0;
  let vx = 0;
  for (let i = 0; i < hidden; i++) {
    vMean += v[i]!;
    vx += v[i]! * xhat[i]!;
  }
  vMean /= hidden;
  vx /= hidden;
  const gradH = new Float64Array(hidden);
  for (let i = 0; i < hidden; i++) gradH[i] = (v[i]! - vMean - xhat[i]! * vx) / sigma;
  const g = new Float64Array(inDim);
  for (let i = 0; i < hidden; i++) {
    const off = i * inDim;
    const gh = gradH[i]!;
    for (let j = 0; j < inDim; j++) g[j] = g[j]! + b.w1[off + j]! * gh;
  }
  return g;
}

/** Grad-CAM on the last conv block [C, h, w], scaled to [0, 1] and resized to the model grid. */
export function gradCam(b: Bundle, emb: Float32Array, conv: Float32Array, cls: number, ch: number, hw: number, size: number): Float32Array {
  const weights = headInputGradient(b, emb, cls);
  const n = hw * hw;
  const cam = new Float32Array(n);
  let peak = 0;
  for (let p = 0; p < n; p++) {
    let acc = 0;
    for (let c = 0; c < ch; c++) acc += weights[c]! * conv[c * n + p]!;
    const v = Math.max(acc, 0);
    cam[p] = v;
    if (v > peak) peak = v;
  }
  if (peak > 1e-12) for (let p = 0; p < n; p++) cam[p] = cam[p]! / peak;
  const big = resizeLinear(cam, hw, hw, size, size);
  for (let i = 0; i < big.length; i++) big[i] = Math.min(1, Math.max(0, big[i]!));
  return big;
}

// ------------------------------------------------------------------------------------------------ analysis

export interface RawOutputs {
  logits: Float32Array; // [3]
  segLogits: Float32Array; // [H*W]
  embeddings: Float32Array; // [512]
  lastConv: Float32Array; // [512 * 8 * 8]
}

export interface Geometry {
  nativeW: number;
  nativeH: number;
  pixelSpacingMm: number;
  sliceThicknessMm: number;
  spacingFromDicom?: boolean;
}

export interface Pixels {
  slice: Uint8Array; // model-grid grey, 0-255
  mask: Uint8Array; // 0 / 255
  cam: Uint8Array; // 0-255
}

const r = (x: number, d: number) => {
  const f = 10 ** d;
  return Math.round(x * f) / f;
};

/** The same decision, measurements and maps as SliceService.analyze_model_grid, minus PNG encoding. */
export function analyse(
  out: RawOutputs,
  img01: Float32Array,
  b: Bundle,
  g: Geometry,
): { result: Omit<SliceAnalysis, 'images'>; pixels: Pixels } {
  const m = b.meta;
  const [W, H] = m.input_size;
  const P = (i: number) => probs[i]!;
  const T = m.temperature;
  const z = Array.from(out.logits, (v) => v);
  const probs = softmax(z.map((v) => v / T));
  let top = 0;
  for (let i = 1; i < probs.length; i++) if (P(i) > P(top)) top = i;
  const inSet = probs.map((p, i) => 1 - p <= m.q_hat_per_class[i]!);
  inSet[top] = true;
  const conformal = m.class_names.filter((_, i) => inSet[i]);
  const energy = -T * logSumExp(z.map((v) => v / T));
  const oodScore = mahalanobis(out.embeddings, b);
  const isOod = oodScore > m.ood_threshold;

  const reasons: string[] = [];
  if (conformal.length > 1) reasons.push(`conformal set has ${conformal.length} classes`);
  if (isOod) reasons.push('out of distribution');
  if (P(top) < m.confidence_threshold) reasons.push('confidence below threshold');

  const mask = new Uint8Array(W * H);
  let maskSum = 0;
  for (let i = 0; i < mask.length; i++) {
    if (out.segLogits[i]! > 0) {
      mask[i] = 255;
      maskSum++;
    }
  }
  const gsy = (g.pixelSpacingMm * g.nativeH) / H;
  const gsx = (g.pixelSpacingMm * g.nativeW) / W;
  const gridSpacing = Math.sqrt(gsx * gsy);
  const areaMm2 = maskSum * gsx * gsy;
  const rect = maskSum >= 5 ? minAreaRectOfLargestComponent(mask, W, H) : null;
  let rano: SliceAnalysis['measurements']['rano'] = null;
  if (rect && rect.major > 0) {
    const major = r(rect.major * gridSpacing, 2);
    const minor = r(rect.minor * gridSpacing, 2);
    const pt = (p: [number, number]): Point => [r(p[0], 2), r(p[1], 2)];
    rano = {
      major_mm: major,
      minor_mm: minor,
      product_cm2: r((major * minor) / 100, 3),
      major_line: [pt(rect.majorLine[0]), pt(rect.majorLine[1])],
      minor_line: [pt(rect.minorLine[0]), pt(rect.minorLine[1])],
    };
  }

  const ch = out.embeddings.length;
  const hw = Math.round(Math.sqrt(out.lastConv.length / ch));
  const cam = gradCam(b, out.embeddings, out.lastConv, top, ch, hw, W);
  const camU8 = new Uint8Array(cam.length);
  for (let i = 0; i < cam.length; i++) camU8[i] = Math.floor(cam[i]! * 255);
  const sliceU8 = new Uint8Array(img01.length);
  for (let i = 0; i < img01.length; i++) sliceU8[i] = Math.floor(Math.min(1, Math.max(0, img01[i]!)) * 255);

  return {
    result: {
      prediction: {
        label: m.class_names[top]!,
        probabilities: Object.fromEntries(m.class_names.map((n, i) => [n, r(P(i), 4)])),
        conformal_set: conformal,
        coverage_target: m.coverage_target,
      },
      decision: {
        accepted: reasons.length === 0,
        reasons,
        ood: { method: 'mahalanobis', score: r(oodScore, 2), threshold: r(m.ood_threshold, 2), is_ood: isOod, energy: r(energy, 4) },
      },
      measurements: {
        pixel_spacing_mm: r(g.pixelSpacingMm, 4),
        model_grid_spacing_mm: r(gridSpacing, 4),
        slice_thickness_mm: r(g.sliceThicknessMm, 3),
        spacing_from_dicom: !!g.spacingFromDicom,
        native_size: [g.nativeW, g.nativeH],
        area_mm2: r(areaMm2, 1),
        volume_estimate_cm3: r((areaMm2 * g.sliceThicknessMm) / 1000, 3),
        rano,
      },
      model: { model_id: `${m.model_id}-int8-browser`, sha256: m.model_sha256 },
    },
    pixels: { slice: sliceU8, mask, cam: camU8 },
  };
}
