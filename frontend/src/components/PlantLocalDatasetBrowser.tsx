import { ChevronLeft, ChevronRight, Play, Shuffle } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { LocalDatasetUnavailableCard } from './LocalDatasetUnavailableCard';
import { ErrorState, LoadingState } from './StatePanels';
import { StatusBadge } from './StatusBadge';
import { apiClient } from '../services/apiClient';
import type {
  DatasetSplitLabel,
  LocalImageDatasetStatus,
  LocalImageRecordDetail,
  LocalImageRecordsPage,
} from '../types/api';

interface PlantLocalDatasetBrowserProps {
  policyInvalid: boolean;
  predicting: boolean;
  onPredictRecord: (recordId: string) => void;
  onBackToUpload: () => void;
  selectedRecordId: string | null;
  onSelectionChange: (detail: LocalImageRecordDetail | null) => void;
}

const PAGE_LIMIT = 12;

const SPLIT_OPTIONS: Array<{ value: '' | DatasetSplitLabel; label: string }> = [
  { value: '', label: 'All Splits' },
  { value: 'train', label: 'Train' },
  { value: 'validation', label: 'Validation' },
  { value: 'test', label: 'Test' },
  { value: 'unknown', label: 'Unknown' },
];

export function PlantLocalDatasetBrowser({
  policyInvalid,
  predicting,
  onPredictRecord,
  onBackToUpload,
  selectedRecordId,
  onSelectionChange,
}: PlantLocalDatasetBrowserProps) {
  const [status, setStatus] = useState<LocalImageDatasetStatus | null>(null);
  const [statusLoading, setStatusLoading] = useState(true);
  const [statusError, setStatusError] = useState<Error | null>(null);

  const [plantFilter, setPlantFilter] = useState('');
  const [classFilter, setClassFilter] = useState('');
  const [splitFilter, setSplitFilter] = useState<'' | DatasetSplitLabel>('');
  const [offset, setOffset] = useState(0);

  const [page, setPage] = useState<LocalImageRecordsPage | null>(null);
  const [pageLoading, setPageLoading] = useState(false);
  const [pageError, setPageError] = useState<Error | null>(null);

  const [detail, setDetail] = useState<LocalImageRecordDetail | null>(null);
  const [actionLoading, setActionLoading] = useState(false);

  const loadStatus = useCallback(async () => {
    setStatusLoading(true);
    setStatusError(null);
    try {
      const resp = await apiClient.getLocalImageStatus();
      setStatus(resp);
    } catch (err) {
      setStatusError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      setStatusLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  const loadPage = useCallback(async () => {
    if (!status?.available) return;
    setPageLoading(true);
    setPageError(null);
    try {
      const resp = await apiClient.getLocalImageRecords({
        plant: plantFilter || undefined,
        class_name: classFilter || undefined,
        split: splitFilter || undefined,
        offset,
        limit: PAGE_LIMIT,
      });
      setPage(resp);
    } catch (err) {
      setPageError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      setPageLoading(false);
    }
  }, [status?.available, plantFilter, classFilter, splitFilter, offset]);

  useEffect(() => {
    void loadPage();
  }, [loadPage]);

  const selectRecordById = async (recordId: string) => {
    setActionLoading(true);
    setPageError(null);
    try {
      const recDetail = await apiClient.getLocalImageDetail(recordId, {
        plant: plantFilter || undefined,
        class_name: classFilter || undefined,
        split: splitFilter || undefined,
      });
      setDetail(recDetail);
      onSelectionChange(recDetail);
    } catch (err) {
      setPageError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      setActionLoading(false);
    }
  };

  const handleRandom = async (scope: 'class' | 'all') => {
    setActionLoading(true);
    setPageError(null);
    try {
      const recDetail = await apiClient.getLocalImageRandom(
        scope === 'class'
          ? {
              plant: plantFilter || undefined,
              class_name: classFilter || undefined,
              split: splitFilter || undefined,
            }
          : {},
      );
      setDetail(recDetail);
      onSelectionChange(recDetail);
    } catch (err) {
      setPageError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      setActionLoading(false);
    }
  };

  if (statusLoading) {
    return <LoadingState message="Checking local PlantVillage dataset availability..." />;
  }

  if (statusError) {
    return (
      <ErrorState
        title="Unable to query local dataset status"
        error={statusError}
        onRetry={() => void loadStatus()}
      />
    );
  }

  if (!status || !status.available) {
    return (
      <LocalDatasetUnavailableCard
        title="Local PlantVillage Dataset Not Configured"
        envVar="ECOVISION_LOCAL_PLANT_DATASET_DIR"
        exampleValue="<path-to-plantvillage>\raw\color"
        message={
          status?.message ??
          'Set ECOVISION_LOCAL_PLANT_DATASET_DIR to enable local dataset browsing.'
        }
        extraNote={status?.browser_note}
        fallbackLabel="Switch to Upload Your Own Image"
        onFallback={onBackToUpload}
      />
    );
  }

  const availableClasses =
    plantFilter
      ? status.plants.find((p) => p.plant === plantFilter)?.classes ?? []
      : status.plants.flatMap((p) => p.classes);

  const selected = detail && detail.record.record_id === selectedRecordId ? detail : detail;

  return (
    <div data-testid="plant-local-browser" className="space-y-4">
      <div className="rounded-xl border border-borderline bg-subtle p-3.5 space-y-2 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge tone="success">Local Archive Ready</StatusBadge>
            <span className="font-medium text-ink tabular-nums">
              {status.total_records.toLocaleString()} images
            </span>
            <span className="text-ink-muted">
              · {status.plant_count} plants · {status.class_count} classes
            </span>
          </div>
          <span className="text-[11px] text-ink-muted">
            Splits: train {status.splits_summary.train ?? 0} · val{' '}
            {status.splits_summary.validation ?? 0} · test {status.splits_summary.test ?? 0} ·
            unknown {status.splits_summary.unknown ?? 0}
          </span>
        </div>
        <p className="text-[11px] text-ink-muted leading-relaxed">
          {status.browser_note} Selecting random samples is for interactive testing only — not an
          independent evaluation metric or claim of real-world generalization.
        </p>
      </div>

      {/* Filters & Random actions */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <label className="space-y-1 text-xs">
          <span className="font-medium text-ink-secondary">Plant Species</span>
          <select
            aria-label="Filter by plant species"
            value={plantFilter}
            onChange={(e) => {
              setPlantFilter(e.target.value);
              setClassFilter('');
              setOffset(0);
            }}
            className="eco-input w-full"
          >
            <option value="">All Plants ({status.plant_count})</option>
            {status.plants.map((p) => (
              <option key={p.plant} value={p.plant}>
                {p.plant} ({p.count.toLocaleString()})
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1 text-xs">
          <span className="font-medium text-ink-secondary">Disease / Healthy Class</span>
          <select
            aria-label="Filter by disease or healthy class"
            value={classFilter}
            onChange={(e) => {
              setClassFilter(e.target.value);
              setOffset(0);
            }}
            className="eco-input w-full"
          >
            <option value="">All Classes ({availableClasses.length})</option>
            {availableClasses.map((c) => (
              <option key={c.class_name} value={c.class_name}>
                {c.disease} ({c.count.toLocaleString()})
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1 text-xs">
          <span className="font-medium text-ink-secondary">Split Provenance</span>
          <select
            aria-label="Filter by split provenance"
            value={splitFilter}
            onChange={(e) => {
              setSplitFilter(e.target.value as '' | DatasetSplitLabel);
              setOffset(0);
            }}
            className="eco-input w-full"
          >
            {SPLIT_OPTIONS.map((opt) => (
              <option key={opt.label} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => void handleRandom('class')}
          disabled={actionLoading}
          className="eco-btn-secondary py-2 px-3 text-xs"
        >
          <Shuffle className="h-3.5 w-3.5" aria-hidden="true" />
          Random From Selection
        </button>
        <button
          type="button"
          onClick={() => void handleRandom('all')}
          disabled={actionLoading}
          className="eco-btn-secondary py-2 px-3 text-xs"
        >
          <Shuffle className="h-3.5 w-3.5" aria-hidden="true" />
          Random From All Classes
        </button>
      </div>

      {pageError && <ErrorState title="Dataset browsing error" error={pageError} />}

      {/* Paginated thumbnail grid */}
      {pageLoading ? (
        <LoadingState message="Loading image thumbnails..." />
      ) : page && page.items.length > 0 ? (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-4">
            {page.items.map((item) => {
              const isSelected = selected?.record.record_id === item.record_id;
              return (
                <button
                  key={item.record_id}
                  type="button"
                  onClick={() => void selectRecordById(item.record_id)}
                  className={`group rounded-xl border p-2 text-left transition-all ${
                    isSelected
                      ? 'border-accent bg-primary-soft ring-1 ring-accent/40'
                      : 'border-borderline bg-subtle hover:border-border-strong'
                  }`}
                >
                  <div className="aspect-square w-full overflow-hidden rounded-lg bg-canvas mb-2">
                    <img
                      src={item.thumbnail_url}
                      alt={`${item.plant} ${item.disease}`}
                      loading="lazy"
                      className="h-full w-full object-cover"
                    />
                  </div>
                  <div className="truncate text-[11px] font-medium text-ink">{item.disease}</div>
                  <div className="mt-0.5 flex items-center justify-between gap-1 text-[10px] text-ink-muted">
                    <span className="truncate">{item.plant}</span>
                    <span className="uppercase font-mono">{item.split}</span>
                  </div>
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-ink-secondary">
            <span className="tabular-nums">
              Showing {page.offset + 1}–{Math.min(page.offset + page.items.length, page.total)} of{' '}
              {page.total.toLocaleString()}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={page.offset <= 0}
                onClick={() => setOffset((prev) => Math.max(0, prev - PAGE_LIMIT))}
                className="eco-btn-secondary py-1.5 px-2.5 text-xs"
              >
                <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                Prev Page
              </button>
              <button
                type="button"
                disabled={!page.has_more}
                onClick={() => setOffset((prev) => prev + PAGE_LIMIT)}
                className="eco-btn-secondary py-1.5 px-2.5 text-xs"
              >
                Next Page
                <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-dashed border-border-strong bg-subtle px-4 py-8 text-center text-xs text-ink-muted">
          No local images match the selected filters.
        </div>
      )}

      {/* Selected record metadata panel (explicitly separate from model prediction) */}
      {selected && (
        <div
          data-testid="plant-selected-local-record"
          className="rounded-xl border border-border-strong bg-elevated/70 p-4 space-y-3"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-start gap-3 min-w-0">
              <img
                src={selected.record.thumbnail_url}
                alt={`Selected dataset sample ${selected.record.display_label}`}
                className="h-16 w-16 shrink-0 rounded-lg border border-borderline object-cover"
              />
              <div className="min-w-0 space-y-1">
                <div className="text-[10px] font-semibold uppercase tracking-wide text-ink-muted">
                  Selected Dataset Record (Ground Truth — Not Model Output)
                </div>
                <div className="text-sm font-semibold text-ink truncate">
                  {selected.record.display_label}
                </div>
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-ink-muted">
                  <span className="font-mono">ID: {selected.record.record_id.slice(0, 12)}…</span>
                  <StatusBadge tone="neutral">Split: {selected.record.split}</StatusBadge>
                  <span className="tabular-nums">
                    {selected.position_in_scope + 1} / {selected.total_in_scope.toLocaleString()}
                  </span>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={!selected.prev_record_id || actionLoading}
                onClick={() => selected.prev_record_id && void selectRecordById(selected.prev_record_id)}
                className="eco-btn-secondary py-1.5 px-2.5 text-xs"
              >
                <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                Previous
              </button>
              <button
                type="button"
                disabled={!selected.next_record_id || actionLoading}
                onClick={() => selected.next_record_id && void selectRecordById(selected.next_record_id)}
                className="eco-btn-secondary py-1.5 px-2.5 text-xs"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              <button
                type="button"
                disabled={predicting || policyInvalid || actionLoading}
                onClick={() => onPredictRecord(selected.record.record_id)}
                className="eco-btn-primary py-1.5 px-3 text-xs"
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                {predicting ? 'Analyzing...' : 'Predict Selected Image'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
