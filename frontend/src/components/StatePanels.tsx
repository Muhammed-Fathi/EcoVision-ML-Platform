import { AlertCircle, Inbox, Loader2, RefreshCw } from 'lucide-react';
import { ApiClientError } from '../services/apiClient';

export function LoadingState({ message = 'Loading workspace data...' }: { message?: string }) {
  return (
    <div role="status" aria-live="polite" className="space-y-4">
      <div className="eco-card flex items-center gap-3 px-5 py-4 text-sm text-ink-secondary">
        <Loader2 className="h-4 w-4 animate-spin text-accent shrink-0" aria-hidden="true" />
        <span>{message}</span>
      </div>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4" aria-hidden="true">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="eco-card p-5 space-y-3">
            <div className="h-3 w-24 rounded eco-skeleton" />
            <div className="h-7 w-28 rounded eco-skeleton" />
            <div className="h-3 w-40 max-w-full rounded eco-skeleton" />
          </div>
        ))}
      </div>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2" aria-hidden="true">
        <div className="eco-card h-56 eco-skeleton" />
        <div className="eco-card h-56 eco-skeleton" />
      </div>
    </div>
  );
}

interface ErrorStateProps {
  title?: string;
  error: Error | ApiClientError | string;
  onRetry?: () => void;
}

export function ErrorState({ title = 'Unable to load data', error, onRetry }: ErrorStateProps) {
  const message = typeof error === 'string' ? error : error.message;
  const code = error instanceof ApiClientError ? error.code : null;
  const status = error instanceof ApiClientError && error.status > 0 ? error.status : null;

  return (
    <div
      role="alert"
      className="rounded-card border border-danger/35 bg-danger-soft p-5 text-ink shadow-card"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-danger" aria-hidden="true" />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-ink">{title}</h3>
            {code && (
              <span className="rounded-md border border-danger/35 bg-surface px-1.5 py-0.5 font-mono text-[11px] font-medium text-danger">
                {status ? `${status} ` : ''}
                {code}
              </span>
            )}
          </div>
          <p className="mt-1.5 text-sm text-ink-secondary break-words">{message}</p>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 inline-flex items-center gap-1.5 rounded-lg border border-danger/40 bg-surface px-3 py-1.5 text-xs font-semibold text-danger transition-colors hover:bg-elevated"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Retry
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

export function EmptyState({ title, description }: { title: string; description: string }) {
  return (
    <div className="eco-card flex flex-col items-center justify-center gap-2 px-6 py-10 text-center">
      <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-borderline bg-elevated text-ink-muted">
        <Inbox className="h-5 w-5" aria-hidden="true" />
      </div>
      <h3 className="text-sm font-semibold text-ink">{title}</h3>
      <p className="max-w-md text-xs text-ink-secondary leading-relaxed">{description}</p>
    </div>
  );
}

export function UnavailableValue({ label = 'Unavailable' }: { label?: string }) {
  return <span className="italic text-ink-muted">{label}</span>;
}
