import { ChevronLeft, ChevronRight, Download, FileUp, Shuffle } from 'lucide-react';
import { useCallback, useEffect, useRef, useState, type ChangeEvent } from 'react';
import { LocalDatasetUnavailableCard } from './LocalDatasetUnavailableCard';
import { StatusBadge } from './StatusBadge';
import { apiClient } from '../services/apiClient';
import type {
  ClassificationPredictRequest,
  LocalForestDatasetStatus,
  LocalForestRecordResponse,
} from '../types/api';

interface ForestCoverLocalDatasetBarProps {
  activeRecord: LocalForestRecordResponse | null;
  onLoadRecord: (record: LocalForestRecordResponse) => void;
  onImportInput: (input: ClassificationPredictRequest, note: string) => void;
}

const CONTINUOUS_KEYS = [
  'Elevation',
  'Aspect',
  'Slope',
  'Horizontal_Distance_To_Hydrology',
  'Vertical_Distance_To_Hydrology',
  'Horizontal_Distance_To_Roadways',
  'Hillshade_9am',
  'Hillshade_Noon',
  'Hillshade_3pm',
  'Horizontal_Distance_To_Fire_Points',
] as const;

export function ForestCoverLocalDatasetBar({
  activeRecord,
  onLoadRecord,
  onImportInput,
}: ForestCoverLocalDatasetBarProps) {
  const [expanded, setExpanded] = useState(false);
  const [status, setStatus] = useState<LocalForestDatasetStatus | null>(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [coverFilter, setCoverFilter] = useState('');
  const [actionLoading, setActionLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [importMessage, setImportMessage] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const loadStatus = useCallback(async () => {
    setStatusLoading(true);
    setError(null);
    try {
      const resp = await apiClient.getLocalForestStatus();
      setStatus(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStatusLoading(false);
    }
  }, []);

  useEffect(() => {
    if (expanded && status === null && !statusLoading) {
      void loadStatus();
    }
  }, [expanded, status, statusLoading, loadStatus]);

  const handleRandom = async (filtered: boolean) => {
    setActionLoading(true);
    setError(null);
    try {
      const ct = filtered && coverFilter ? Number(coverFilter) : undefined;
      const rec = await apiClient.getLocalForestRandom(ct);
      onLoadRecord(rec);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setActionLoading(false);
    }
  };

  const handleStep = async (targetId: number) => {
    setActionLoading(true);
    setError(null);
    try {
      const ct = coverFilter ? Number(coverFilter) : undefined;
      const rec = await apiClient.getLocalForestRecord(targetId, ct);
      onLoadRecord(rec);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setActionLoading(false);
    }
  };

  const handleImportFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    setError(null);
    setImportMessage(null);
    try {
      const text = await file.text();
      let candidate: Record<string, unknown>;
      let strippedTarget = false;

      if (file.name.toLowerCase().endsWith('.json') || text.trim().startsWith('{')) {
        const parsed: unknown = JSON.parse(text);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          throw new Error('JSON file must contain a single feature object.');
        }
        candidate = { ...(parsed as Record<string, unknown>) };
      } else {
        const lines = text
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter(Boolean);
        if (lines.length < 2) {
          throw new Error('CSV file must include a header row and at least one data row.');
        }
        const headers = lines[0].split(',').map((h) => h.trim());
        const vals = lines[1].split(',').map((v) => v.trim());
        if (headers.length !== vals.length) {
          throw new Error('CSV header and row column counts do not match.');
        }
        candidate = {};
        headers.forEach((h, i) => {
          candidate[h] = vals[i];
        });
      }

      // Guard against target column leakage inside imported custom files.
      for (const targetKey of ['Cover_Type', 'cover_type', 'target', 'label']) {
        if (targetKey in candidate) {
          delete candidate[targetKey];
          strippedTarget = true;
        }
      }

      const parsedInput: Record<string, number> = {};
      for (const key of CONTINUOUS_KEYS) {
        const num = Number(candidate[key]);
        if (!Number.isFinite(num)) {
          throw new Error(`Missing or invalid numeric feature: ${key}.`);
        }
        parsedInput[key] = num;
      }

      const wa = Number(candidate.Wilderness_Area);
      const soil = Number(candidate.Soil_Type);
      if (!Number.isInteger(wa) || wa < 1 || wa > 4) {
        throw new Error('Wilderness_Area must be an integer between 1 and 4.');
      }
      if (!Number.isInteger(soil) || soil < 1 || soil > 40) {
        throw new Error('Soil_Type must be an integer between 1 and 40.');
      }

      const built: ClassificationPredictRequest = {
        Elevation: parsedInput.Elevation,
        Aspect: parsedInput.Aspect,
        Slope: parsedInput.Slope,
        Horizontal_Distance_To_Hydrology: parsedInput.Horizontal_Distance_To_Hydrology,
        Vertical_Distance_To_Hydrology: parsedInput.Vertical_Distance_To_Hydrology,
        Horizontal_Distance_To_Roadways: parsedInput.Horizontal_Distance_To_Roadways,
        Hillshade_9am: parsedInput.Hillshade_9am,
        Hillshade_Noon: parsedInput.Hillshade_Noon,
        Hillshade_3pm: parsedInput.Hillshade_3pm,
        Horizontal_Distance_To_Fire_Points: parsedInput.Horizontal_Distance_To_Fire_Points,
        Wilderness_Area: wa,
        Soil_Type: soil,
      };
      const note = strippedTarget
        ? `Imported ${file.name} (target column removed to prevent leakage; custom input not scored).`
        : `Imported ${file.name} (custom input — no ground truth scored).`;
      setImportMessage(note);
      onImportInput(built, note);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to parse imported CSV/JSON file.');
    }
  };

  return (
    <div className="eco-card p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setExpanded((prev) => !prev)}
            aria-expanded={expanded}
            className="eco-btn-secondary py-1.5 px-3 text-xs"
          >
            {expanded ? 'Hide Local Dataset Browser' : 'Browse Local Covertype Dataset'}
          </button>
          <a
            href={apiClient.getTemplateDownloadUrl('classification', 'csv')}
            download
            className="inline-flex items-center gap-1 rounded-lg border border-borderline bg-subtle px-2.5 py-1.5 text-xs text-ink-secondary hover:text-ink"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            CSV Template
          </a>
          <a
            href={apiClient.getTemplateDownloadUrl('classification', 'json')}
            download
            className="inline-flex items-center gap-1 rounded-lg border border-borderline bg-subtle px-2.5 py-1.5 text-xs text-ink-secondary hover:text-ink"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            JSON Template
          </a>
          <input
            ref={fileRef}
            type="file"
            accept=".csv,.json,text/csv,application/json"
            onChange={(e) => void handleImportFile(e)}
            className="sr-only"
          />
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-1 rounded-lg border border-borderline bg-subtle px-2.5 py-1.5 text-xs text-ink-secondary hover:text-ink"
          >
            <FileUp className="h-3.5 w-3.5" aria-hidden="true" />
            Import CSV / JSON
          </button>
        </div>

        {activeRecord && (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <StatusBadge tone="warning">Split: {activeRecord.split}</StatusBadge>
            <span className="font-mono text-[11px] text-ink-secondary">
              Row #{activeRecord.record_id.toLocaleString()}
            </span>
          </div>
        )}
      </div>

      {importMessage && (
        <p className="text-xs text-accent">{importMessage}</p>
      )}
      {error && (
        <p role="alert" className="text-xs text-danger">{error}</p>
      )}

      {expanded && (
        <div data-testid="forest-local-browser" className="border-t border-borderline pt-3 space-y-3">
          {statusLoading ? (
            <p className="text-xs text-ink-muted">Checking local Covertype dataset...</p>
          ) : !status || !status.available ? (
            <LocalDatasetUnavailableCard
              title="Local UCI Covertype File Not Configured"
              envVar="ECOVISION_LOCAL_FOREST_DATA_PATH"
              exampleValue="<path-to-covertype>\covtype.data"
              message={
                status?.message ??
                'Set ECOVISION_LOCAL_FOREST_DATA_PATH to enable browsing real local Covertype records.'
              }
              extraNote={status?.split_note}
            />
          ) : (
            <div className="space-y-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <StatusBadge tone="success">Local Covertype Ready</StatusBadge>
                  <span className="font-medium text-ink tabular-nums">
                    {status.total_records.toLocaleString()} records
                  </span>
                </div>
                <span className="text-[11px] text-ink-muted">
                  Target Cover_Type is excluded from input features.
                </span>
              </div>

              <div className="flex flex-wrap items-end gap-2">
                <label className="space-y-1">
                  <span className="font-medium text-ink-secondary">Filter Actual Cover Type</span>
                  <select
                    aria-label="Filter Covertype records by actual cover type"
                    value={coverFilter}
                    onChange={(e) => setCoverFilter(e.target.value)}
                    className="eco-input min-w-[200px]"
                  >
                    <option value="">All Cover Types ({status.total_records.toLocaleString()})</option>
                    {status.class_counts.map((c) => (
                      <option key={c.class_id} value={String(c.class_id)}>
                        {c.class_id}: {c.label} ({c.count.toLocaleString()})
                      </option>
                    ))}
                  </select>
                </label>

                <button
                  type="button"
                  disabled={actionLoading}
                  onClick={() => void handleRandom(true)}
                  className="eco-btn-secondary py-2 px-3 text-xs"
                >
                  <Shuffle className="h-3.5 w-3.5" aria-hidden="true" />
                  Random (Class)
                </button>
                <button
                  type="button"
                  disabled={actionLoading}
                  onClick={() => void handleRandom(false)}
                  className="eco-btn-secondary py-2 px-3 text-xs"
                >
                  <Shuffle className="h-3.5 w-3.5" aria-hidden="true" />
                  Random (All)
                </button>

                {activeRecord && (
                  <>
                    <button
                      type="button"
                      disabled={actionLoading || activeRecord.prev_record_id === null}
                      onClick={() =>
                        activeRecord.prev_record_id !== null &&
                        void handleStep(activeRecord.prev_record_id)
                      }
                      className="eco-btn-secondary py-2 px-2.5 text-xs"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                      Prev
                    </button>
                    <button
                      type="button"
                      disabled={actionLoading || activeRecord.next_record_id === null}
                      onClick={() =>
                        activeRecord.next_record_id !== null &&
                        void handleStep(activeRecord.next_record_id)
                      }
                      className="eco-btn-secondary py-2 px-2.5 text-xs"
                    >
                      Next
                      <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </>
                )}
              </div>

              {activeRecord && (
                <p className="text-[11px] text-ink-muted">
                  Loaded record <span className="font-mono text-ink">#{activeRecord.record_id}</span>{' '}
                  ({activeRecord.position_in_scope + 1} / {activeRecord.total_in_scope.toLocaleString()}) —{' '}
                  ground truth <strong className="text-ink">{activeRecord.ground_truth.label}</strong>{' '}
                  held separately from form inputs. {activeRecord.split_note}
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
