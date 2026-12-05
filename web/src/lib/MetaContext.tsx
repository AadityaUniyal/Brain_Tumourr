import { createContext, useContext, type ReactNode } from 'react';
import { api } from '../api/client';
import type { Meta } from '../api/types';
import { useAsync, type AsyncState } from './useAsync';

const MetaContext = createContext<AsyncState<Meta> | null>(null);

export function MetaProvider({ children }: { children: ReactNode }) {
  const state = useAsync((s) => api.meta(s), []);
  return <MetaContext.Provider value={state}>{children}</MetaContext.Provider>;
}

export function useMeta(): AsyncState<Meta> {
  return useContext(MetaContext) ?? { status: 'loading' };
}

export function model3d(meta: Meta | undefined) {
  return meta?.models.find((m) => m.task === '3d_glioma_pipeline');
}
