import { FolderOpen } from 'lucide-react';

interface LocalDatasetUnavailableCardProps {
  title: string;
  envVar: string;
  exampleValue: string;
  message: string;
  extraNote?: string;
  fallbackLabel?: string;
  onFallback?: () => void;
}

/**
 * Graceful empty/unconfigured state for opt-in local dataset browsers (CP04).
 * Never reveals any server filesystem path and keeps upload/manual flows accessible.
 */
export function LocalDatasetUnavailableCard({
  title,
  envVar,
  exampleValue,
  message,
  extraNote,
  fallbackLabel,
  onFallback,
}: LocalDatasetUnavailableCardProps) {
  return (
    <div
      data-testid="local-dataset-unavailable"
      className="rounded-2xl border border-borderline bg-subtle p-5 space-y-3 text-sm"
    >
      <div className="flex items-start gap-3">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-border-strong bg-elevated text-ink-secondary">
          <FolderOpen className="h-4 w-4" aria-hidden="true" />
        </div>
        <div className="space-y-1 min-w-0">
          <h3 className="font-semibold text-ink">{title}</h3>
          <p className="text-xs text-ink-secondary leading-relaxed">{message}</p>
        </div>
      </div>

      <div className="rounded-xl border border-borderline bg-canvas/80 p-3 space-y-1.5 text-xs">
        <div className="font-semibold text-ink">Enable locally (Windows CMD)</div>
        <pre className="overflow-x-auto whitespace-pre-wrap break-all rounded-lg bg-subtle p-2 font-mono text-[11px] text-ink-secondary">
{`set ${envVar}=${exampleValue}
scripts\\run_web.bat`}
        </pre>
        <p className="text-[11px] text-ink-muted">
          Disabled by default for safety and restricted strictly to localhost (`127.0.0.1` / `::1`).
          No raw dataset paths are sent to the browser or committed to Git.
        </p>
      </div>

      {extraNote && (
        <p className="text-[11px] text-ink-muted leading-relaxed">{extraNote}</p>
      )}

      {fallbackLabel && onFallback && (
        <div>
          <button type="button" onClick={onFallback} className="eco-btn-secondary py-2 px-3 text-xs">
            {fallbackLabel}
          </button>
        </div>
      )}
    </div>
  );
}
