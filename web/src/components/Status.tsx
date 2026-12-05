import type { ReactNode } from 'react';
import { errorMessage } from '../api/client';

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <p className="loading" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" /> {label}
    </p>
  );
}

export function ErrorBlock({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  return (
    <div className="callout callout--danger" role="alert">
      <p>{errorMessage(error)}</p>
      {onRetry && (
        <button type="button" className="btn btn--small" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function Callout({ tone = 'info', title, children }: { tone?: 'info' | 'abstain' | 'danger' | 'mock'; title?: string; children: ReactNode }) {
  return (
    <div className={`callout callout--${tone}`}>
      {title && <p className="callout__title">{title}</p>}
      {children}
    </div>
  );
}

export function MockTag({ children = 'MOCK DATA' }: { children?: ReactNode }) {
  return <span className="tag tag--mock">{children}</span>;
}
