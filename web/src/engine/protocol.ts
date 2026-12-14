import type { SliceAnalysis } from '../api/types';

export interface EngineInfo {
  modelId: string;
  modelSha256: string;
  calibration: string;
  threads: number;
  loadMs: number;
  bytes: number;
}

export interface Timings {
  decodeMs: number;
  inferMs: number;
  postMs: number;
}

export type ToWorker =
  | { type: 'load' }
  | { type: 'analyse'; id: number; file: Blob; pixelSpacingMm: number; sliceThicknessMm: number };

export type FromWorker =
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'ready'; info: EngineInfo }
  | { type: 'result'; id: number; result: SliceAnalysis; timings: Timings; info: EngineInfo }
  | { type: 'error'; id?: number; message: string };
