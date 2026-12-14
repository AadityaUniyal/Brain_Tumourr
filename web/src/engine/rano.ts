/**
 * RANO bidirectional diameters from a mask, ported from src/inference/tumor_quantification.py:
 * the largest lesion (8-connected, as OpenCV's external contours treat it), its minimum-area rotated rectangle
 * (cv2.minAreaRect), and the two lines through the rectangle's centre parallel to its sides.
 */
type P = [number, number];

export interface RanoRect {
  major: number; // px
  minor: number; // px
  majorLine: [P, P];
  minorLine: [P, P];
}

/** Pixel coordinates of the largest 8-connected component of a 0/255 mask. */
export function largestComponent(mask: Uint8Array, w: number, h: number): P[] {
  const label = new Int32Array(w * h);
  let best: P[] = [];
  let next = 1;
  const stack: number[] = [];
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || label[start]) continue;
    const pts: P[] = [];
    label[start] = next;
    stack.push(start);
    while (stack.length) {
      const i = stack.pop()!;
      const x = i % w;
      const y = (i - x) / w;
      pts.push([x, y]);
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= w || (!dx && !dy)) continue;
          const j = yy * w + xx;
          if (mask[j] && !label[j]) {
            label[j] = next;
            stack.push(j);
          }
        }
      }
    }
    if (pts.length > best.length) best = pts;
    next++;
  }
  return best;
}

/** Convex hull (Andrew's monotone chain), counter-clockwise, no collinear points. */
export function convexHull(points: P[]): P[] {
  const pts = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (pts.length < 3) return pts;
  const cross = (o: P, a: P, b: P) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: P[] = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2]!, lower[lower.length - 1]!, p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: P[] = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i]!;
    while (upper.length >= 2 && cross(upper[upper.length - 2]!, upper[upper.length - 1]!, p) <= 0) upper.pop();
    upper.push(p);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

function polygonArea(poly: P[]): number {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i]!;
    const [x2, y2] = poly[(i + 1) % poly.length]!;
    a += x1 * y2 - x2 * y1;
  }
  return Math.abs(a) / 2;
}

/** Minimum-area enclosing rectangle by rotating calipers: one side lies on a hull edge. Returns its 4 corners. */
export function minAreaRect(hull: P[]): P[] | null {
  if (hull.length < 3) return null;
  let best: { area: number; corners: P[] } | null = null;
  for (let i = 0; i < hull.length; i++) {
    const [x1, y1] = hull[i]!;
    const [x2, y2] = hull[(i + 1) % hull.length]!;
    const len = Math.hypot(x2 - x1, y2 - y1);
    if (len === 0) continue;
    const ux = (x2 - x1) / len;
    const uy = (y2 - y1) / len;
    let minU = Infinity;
    let maxU = -Infinity;
    let minV = Infinity;
    let maxV = -Infinity;
    for (const [x, y] of hull) {
      const u = x * ux + y * uy;
      const v = -x * uy + y * ux;
      if (u < minU) minU = u;
      if (u > maxU) maxU = u;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const area = (maxU - minU) * (maxV - minV);
    if (!best || area < best.area - 1e-9) {
      const at = (u: number, v: number): P => [u * ux - v * uy, u * uy + v * ux];
      best = { area, corners: [at(minU, minV), at(maxU, minV), at(maxU, maxV), at(minU, maxV)] };
    }
  }
  return best?.corners ?? null;
}

const mid = (a: P, b: P): P => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const dist = (a: P, b: P) => Math.hypot(a[0] - b[0], a[1] - b[1]);

export function minAreaRectOfLargestComponent(mask: Uint8Array, w: number, h: number): RanoRect | null {
  const comp = largestComponent(mask, w, h);
  if (comp.length < 5) return null;
  const hull = convexHull(comp);
  // cv2.contourArea(c) < 4 on the outer contour; the hull area is the closest torch-free stand-in.
  if (hull.length < 3 || polygonArea(hull) < 4) return null;
  const box = minAreaRect(hull);
  if (!box) return null;
  const [p0, p1, p2, p3] = box as [P, P, P, P];
  const d01 = dist(p0, p1);
  const d12 = dist(p1, p2);
  return d01 >= d12
    ? { major: d01, minor: d12, majorLine: [mid(p0, p3), mid(p1, p2)], minorLine: [mid(p0, p1), mid(p2, p3)] }
    : { major: d12, minor: d01, majorLine: [mid(p0, p1), mid(p2, p3)], minorLine: [mid(p0, p3), mid(p1, p2)] };
}
