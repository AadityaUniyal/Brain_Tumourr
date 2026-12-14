/// <reference types="vitest/config" />
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { defaultClientConditions, defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

/** The WebAssembly runtime is ~15 MB; ship a gzip copy (~4 MB) that the server sends to browsers accepting gzip. */
function precompressWasm(): Plugin {
  return {
    name: 'sulcus-precompress-wasm',
    apply: 'build',
    closeBundle() {
      const dir = 'dist/assets';
      for (const f of readdirSync(dir)) if (f.endsWith('.wasm')) writeFileSync(`${dir}/${f}.gz`, gzipSync(readFileSync(`${dir}/${f}`), { level: 9 }));
    },
  };
}

// `base: './'` emits relative asset URLs; index.html sets <base href="/"> so deep links such as
// /cases/ABC still resolve assets from the site root when FastAPI serves dist/ at `/`.
export default defineConfig({
  base: './',
  plugins: [react(), precompressWasm()],
  worker: { format: 'es' },
  // onnxruntime-web's default build inlines its thread loader, so threads would start from our own worker script.
  // This condition selects the build that loads it from a separate file (see src/engine/engine.worker.ts).
  resolve: { conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions] },
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: false },
      '/health': { target: 'http://127.0.0.1:8000', changeOrigin: false },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    css: false,
    // Page tests render the full app shell; under parallel load on small CI runners 5 s is too tight.
    testTimeout: 20000,
  },
});
