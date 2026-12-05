// Generates a tiny synthetic "MOCK DATA" 3D case for the frontend mock mode.
// Output: src/mock/assets/{t1,t1ce,t2,flair,seg}.nii.gz + thumb.png
// It is a 32^3 phantom: an ellipsoidal "head" with a spherical lesion (necrotic core, enhancing rim,
// oedema shell). It is NOT derived from any patient data. Run: npm run gen:mock-nifti
import { gzipSync, deflateSync } from 'node:zlib';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const N = 32;
const VOX_MM = 3;
const outDir = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'mock', 'assets');
mkdirSync(outDir, { recursive: true });

// Deterministic pseudo-random noise (LCG) so the output is reproducible.
let seed = 12345;
const rand = () => {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 0xffffffff;
};

const lesion = { x: 19, y: 18, z: 17 }; // voxel centre, right of midline
const idx = (x, y, z) => x + y * N + z * N * N;

function region(x, y, z) {
  const hx = (x - 15.5) / 13, hy = (y - 15.5) / 14.5, hz = (z - 15.5) / 12;
  const inHead = hx * hx + hy * hy + hz * hz <= 1;
  if (!inHead) return 'air';
  const d = Math.hypot(x - lesion.x, y - lesion.y, z - lesion.z);
  if (d <= 2.2) return 'necrotic';
  if (d <= 3.6) return 'enhancing';
  if (d <= 6.0) return 'oedema';
  const shell = hx * hx + hy * hy + hz * hz;
  return shell > 0.8 ? 'csf' : 'brain';
}

const contrast = {
  //          air  brain  csf  necrotic enhancing oedema
  t1:    { air: 0, brain: 620, csf: 250, necrotic: 280, enhancing: 560, oedema: 470 },
  t1ce:  { air: 0, brain: 640, csf: 260, necrotic: 300, enhancing: 1250, oedema: 500 },
  t2:    { air: 0, brain: 520, csf: 1300, necrotic: 1250, enhancing: 900, oedema: 1050 },
  flair: { air: 0, brain: 560, csf: 120, necrotic: 420, enhancing: 900, oedema: 1150 },
};
const labelOf = { necrotic: 1, oedema: 2, enhancing: 3 };

function niftiHeader(datatype, bitpix, calMax) {
  const buf = Buffer.alloc(352);
  buf.writeInt32LE(348, 0); // sizeof_hdr
  buf.writeInt16LE(3, 40); // dim[0]
  buf.writeInt16LE(N, 42);
  buf.writeInt16LE(N, 44);
  buf.writeInt16LE(N, 46);
  for (let i = 4; i < 8; i++) buf.writeInt16LE(1, 40 + i * 2);
  buf.writeInt16LE(datatype, 70);
  buf.writeInt16LE(bitpix, 72);
  buf.writeFloatLE(1, 76); // pixdim[0] = qfac
  buf.writeFloatLE(VOX_MM, 80);
  buf.writeFloatLE(VOX_MM, 84);
  buf.writeFloatLE(VOX_MM, 88);
  buf.writeFloatLE(352, 108); // vox_offset
  buf.writeFloatLE(1, 112); // scl_slope
  buf.writeFloatLE(0, 116); // scl_inter
  buf.writeUInt8(10 + 8, 123); // xyzt_units: mm + s
  buf.writeFloatLE(calMax, 124); // cal_max
  buf.writeFloatLE(0, 128); // cal_min
  buf.write('MOCK DATA synthetic phantom', 148, 'ascii'); // descrip (80 bytes)
  buf.writeInt16LE(1, 252); // qform_code
  buf.writeInt16LE(1, 254); // sform_code
  const off = -((N - 1) * VOX_MM) / 2;
  buf.writeFloatLE(off, 268); // qoffset_x
  buf.writeFloatLE(off, 272);
  buf.writeFloatLE(off, 276);
  const srow = [
    [VOX_MM, 0, 0, off],
    [0, VOX_MM, 0, off],
    [0, 0, VOX_MM, off],
  ];
  srow.forEach((row, r) => row.forEach((v, c) => buf.writeFloatLE(v, 280 + r * 16 + c * 4)));
  buf.write('n+1\0', 344, 'ascii');
  return buf;
}

function writeVolume(name, values, datatype, bitpix, calMax) {
  const data = Buffer.alloc(values.length * (bitpix / 8));
  values.forEach((v, i) => (bitpix === 8 ? data.writeUInt8(v, i) : data.writeInt16LE(v, i * 2)));
  const file = Buffer.concat([niftiHeader(datatype, bitpix, calMax), data]);
  writeFileSync(join(outDir, `${name}.nii.gz`), gzipSync(file));
}

const regions = new Array(N * N * N);
for (let z = 0; z < N; z++) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) regions[idx(x, y, z)] = region(x, y, z);

const volumes = {};
for (const [seq, table] of Object.entries(contrast)) {
  const vals = regions.map((r) => (r === 'air' ? Math.round(rand() * 20) : Math.round(table[r] * (0.93 + rand() * 0.14))));
  volumes[seq] = vals;
  writeVolume(seq, vals, 4, 16, 1400); // DT_INT16
}
writeVolume('seg', regions.map((r) => labelOf[r] ?? 0), 2, 8, 3); // DT_UINT8

// Thumbnail: axial FLAIR slice through the lesion, 4x nearest-neighbour upscale, 8-bit grayscale PNG.
const S = 4, W = N * S;
const raw = Buffer.alloc((W + 1) * W);
for (let py = 0; py < W; py++) {
  raw[py * (W + 1)] = 0; // filter: none
  for (let px = 0; px < W; px++) {
    const x = Math.floor(px / S), y = N - 1 - Math.floor(py / S); // flip so anterior is up
    const v = volumes.flair[idx(x, y, lesion.z)];
    raw[py * (W + 1) + 1 + px] = Math.min(255, Math.round((v / 1300) * 255));
  }
}
const crcTable = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
const crc32 = (b) => {
  let c = 0xffffffff;
  for (const byte of b) c = crcTable[(c ^ byte) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
};
const chunk = (type, data) => {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
};
const ihdr = Buffer.alloc(13);
ihdr.writeUInt32BE(W, 0);
ihdr.writeUInt32BE(W, 4);
ihdr[8] = 8; // bit depth
ihdr[9] = 0; // grayscale
const png = Buffer.concat([
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
  chunk('IHDR', ihdr),
  chunk('IDAT', deflateSync(raw)),
  chunk('IEND', Buffer.alloc(0)),
]);
writeFileSync(join(outDir, 'thumb.png'), png);

const counts = { 1: 0, 2: 0, 3: 0 };
regions.forEach((r) => labelOf[r] && counts[labelOf[r]]++);
const cm3 = (n) => +((n * VOX_MM ** 3) / 1000).toFixed(2);
console.log(`Wrote mock volumes to ${outDir}`);
console.log(`Label volumes (cm3): necrotic ${cm3(counts[1])}, oedema ${cm3(counts[2])}, enhancing ${cm3(counts[3])}`);
