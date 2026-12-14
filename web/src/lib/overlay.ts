import type { SliceAnalysis } from '../api/types';

const load = (src: string) =>
  new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('image failed to load'));
    img.src = src;
  });

/**
 * The slice with the predicted tumour outline and RANO lines burnt in, as a PNG data URL (for reports and downloads).
 * Returns null where canvas is unavailable.
 */
export async function composeOverlay(a: SliceAnalysis, scale = 2): Promise<string | null> {
  const [w, h] = a.images.size;
  const c = document.createElement('canvas');
  c.width = w * scale;
  c.height = h * scale;
  const ctx = c.getContext('2d');
  if (!ctx) return null;
  const [slice, mask] = await Promise.all([load(a.images.slice_png), load(a.images.mask_png)]);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(slice, 0, 0, c.width, c.height);

  // Mask edge: a pixel inside the mask with any 4-neighbour outside.
  const m = document.createElement('canvas');
  m.width = w;
  m.height = h;
  const mctx = m.getContext('2d');
  if (mctx) {
    mctx.drawImage(mask, 0, 0);
    const px = mctx.getImageData(0, 0, w, h).data;
    const inside = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && px[(y * w + x) * 4]! > 127;
    ctx.fillStyle = 'rgba(215, 255, 94, 0.18)';
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) if (inside(x, y)) ctx.fillRect(x * scale, y * scale, scale, scale);
    ctx.fillStyle = '#d7ff5e';
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        if (inside(x, y) && (!inside(x - 1, y) || !inside(x + 1, y) || !inside(x, y - 1) || !inside(x, y + 1)))
          ctx.fillRect(x * scale, y * scale, scale, scale);
  }
  const r = a.measurements.rano;
  if (r) {
    ctx.lineWidth = 1.5 * scale;
    for (const [line, colour] of [
      [r.major_line, '#ffffff'],
      [r.minor_line, '#9fd3ff'],
    ] as const) {
      ctx.strokeStyle = colour;
      ctx.beginPath();
      ctx.moveTo(line[0][0] * scale, line[0][1] * scale);
      ctx.lineTo(line[1][0] * scale, line[1][1] * scale);
      ctx.stroke();
    }
  }
  return c.toDataURL('image/png');
}

export function download(href: string, name: string) {
  const a = document.createElement('a');
  a.href = href;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

export function downloadJson(data: unknown, name: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  download(url, name);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
