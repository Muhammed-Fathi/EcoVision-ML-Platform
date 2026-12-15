import { StatusBadge } from './StatusBadge';
import type { DatasetSplitLabel } from '../types/api';
import { formatDurationMs, formatNumber, formatPercent } from '../utils/formatters';

interface DatasetComparisonCardProps {
  sourceLabel: string;
  recordId: string;
  split?: DatasetSplitLabel;
  splitNote?: string;
  actualLabel?: string | null;
  predictionLabel: string;
  confidence?: number | null;
  confidenceLabel?: string;
  task: 'classification' | 'regression' | 'images';
  abstained?: boolean;
  isCorrect?: boolean | null;
  actualValue?: number | null;
  predictedValue?: number | null;
  unit?: string;
  elapsedMs: number;
  hasGroundTruth: boolean;
  isCustomInput?: boolean;
}

const SPLIT_TONES: Record<DatasetSplitLabel, 'neutral' | 'gold' | 'info' | 'warning'> = {
  train: 'neutral',
  validation: 'gold',
  test: 'info',
  unknown: 'warning',
};

const SPLIT_LABELS: Record<DatasetSplitLabel, string> = {
  train: 'Train',
  validation: 'Validation',
  test: 'Test',
  unknown: 'Unknown',
};

/**
 * Shared provenance and actual-vs-predicted comparison panel (CP04).
 *
 * Strictly separates dataset ground truth from model output and evaluation.
 * Custom inputs without ground truth are never labeled correct/incorrect, and
 * abstained image results never emit a definitive diagnosis comparison.
 */
export function DatasetComparisonCard({
  sourceLabel,
  recordId,
  split = 'unknown',
  splitNote,
  actualLabel,
  predictionLabel,
  confidence,
  confidenceLabel = 'Raw Confidence (uncalibrated)',
  task,
  abstained = false,
  isCorrect = null,
  actualValue = null,
  predictedValue = null,
  unit = '',
  elapsedMs,
  hasGroundTruth,
  isCustomInput = false,
}: DatasetComparisonCardProps) {
  const showRegressionError =
    task === 'regression' &&
    hasGroundTruth &&
    actualValue !== null &&
    predictedValue !== null &&
    Number.isFinite(actualValue) &&
    Number.isFinite(predictedValue);
  const absError = showRegressionError ? Math.abs(predictedValue - actualValue) : null;
  const signedError = showRegressionError ? predictedValue - actualValue : null;

  return (
    <section
      data-testid="dataset-comparison-card"
      aria-label="Provenance and ground-truth comparison"
      className="rounded-xl border border-borderline bg-subtle/90 p-3.5 space-y-3 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderline pb-2">
        <div className="font-semibold text-ink">Provenance &amp; Evaluation</div>
        <span data-testid="comparison-split-badge" className="inline-flex">
          <StatusBadge tone={SPLIT_TONES[split]}>Split: {SPLIT_LABELS[split]}</StatusBadge>
        </span>
      </div>

      {/* Metadata block */}
      <dl className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
        <div>
          <dt className="text-[10px] uppercase tracking-wide text-ink-muted">Data Source</dt>
          <dd className="font-medium text-ink">{sourceLabel}</dd>
        </div>
        <div>
          <dt className="text-[10px] uppercase tracking-wide text-ink-muted">Record ID</dt>
          <dd className="font-mono text-[11px] text-ink-secondary break-all">{recordId}</dd>
        </div>
      </dl>

      {/* Strictly separated Ground Truth vs Model Output vs Evaluation */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div className="rounded-lg border border-borderline bg-elevated/60 p-2.5 space-y-1">
          <div className="text-[10px] font-semibold uppercase tracking-wide text-ink-muted">
            Dataset Ground Truth (Not Input)
          </div>
          {hasGroundTruth ? (
            <div className="font-medium text-ink break-words">
              {task === 'regression' && actualValue !== null
                ? `${formatNumber(actualValue, 2)} ${unit}`.trim()
                : actualLabel ?? 'Available'}
            </div>
          ) : (
            <div className="text-ink-muted italic">
              {isCustomInput ? 'No ground truth (custom input)' : 'Not available'}
            </div>
          )}
        </div>

        <div className="rounded-lg border border-borderline bg-elevated/60 p-2.5 space-y-1">
          <div className="text-[10px] font-semibold uppercase tracking-wide text-ink-muted">
            {abstained ? 'Uncertainty Decision' : 'Model Output'}
          </div>
          <div className="font-medium text-ink break-words">{predictionLabel}</div>
          {!abstained && confidence !== undefined && confidence !== null && (
            <div className="text-[11px] text-ink-muted tabular-nums">
              {confidenceLabel}: {formatPercent(confidence, 2)}
            </div>
          )}
        </div>
      </div>

      {/* Evaluation outcome */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-borderline bg-canvas/50 px-3 py-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[10px] font-semibold uppercase tracking-wide text-ink-muted">
            Evaluation
          </span>
          {!hasGroundTruth ? (
            <StatusBadge tone="neutral">Not Scored (No Ground Truth)</StatusBadge>
          ) : abstained ? (
            <StatusBadge tone="warning">Withheld (Abstained)</StatusBadge>
          ) : task === 'regression' && absError !== null ? (
            <span className="font-mono text-[11px] font-semibold text-ink tabular-nums">
              Abs Error: {formatNumber(absError, 2)} {unit}{' '}
              <span className="font-normal text-ink-muted">
                ({signedError !== null && signedError >= 0 ? '+' : ''}
                {signedError !== null ? formatNumber(signedError, 2) : ''} {unit})
              </span>
            </span>
          ) : isCorrect === true ? (
            <StatusBadge tone="success">Correct (Single Sample)</StatusBadge>
          ) : isCorrect === false ? (
            <StatusBadge tone="danger">Incorrect (Single Sample)</StatusBadge>
          ) : (
            <StatusBadge tone="neutral">Unavailable</StatusBadge>
          )}
        </div>
        <span className="text-[11px] text-ink-muted tabular-nums">
          Inference: {formatDurationMs(elapsedMs)}
        </span>
      </div>

      {splitNote && <p className="text-[10px] text-ink-muted leading-relaxed">{splitNote}</p>}
      <p className="text-[10px] text-ink-muted leading-relaxed">
        Single random or manual samples are for interactive testing only — never independent
        model evaluation or evidence of real-world generalization.
      </p>
    </section>
  );
}
