import { ChevronLeft, ChevronRight, CalendarClock, Shuffle } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { LocalDatasetUnavailableCard } from './LocalDatasetUnavailableCard';
import { ErrorState, LoadingState } from './StatePanels';
import { StatusBadge } from './StatusBadge';
import { apiClient } from '../services/apiClient';
import type {
  DatasetSplitLabel,
  LocalAirQualitySequenceResponse,
  LocalAirQualityStatus,
} from '../types/api';

interface AirQualityLocalHistoryBrowserProps {
  onSequenceLoaded: (seq: LocalAirQualitySequenceResponse) => void;
  activeSequence: LocalAirQualitySequenceResponse | null;
  onFallbackToDemo: () => void;
}

const SPLIT_OPTIONS: Array<{ value: '' | DatasetSplitLabel; label: string }> = [
  { value: '', label: 'All Splits' },
  { value: 'train', label: 'Train' },
  { value: 'validation', label: 'Validation' },
  { value: 'test', label: 'Test' },
];

export function AirQualityLocalHistoryBrowser({
  onSequenceLoaded,
  activeSequence,
  onFallbackToDemo,
}: AirQualityLocalHistoryBrowserProps) {
  const [status, setStatus] = useState<LocalAirQualityStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);
  const [actionLoading, setActionLoading] = useState(false);

  const [station, setStation] = useState('');
  const [timestamp, setTimestamp] = useState('');
  const [splitFilter, setSplitFilter] = useState<'' | DatasetSplitLabel>('');

  const loadStatus = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await apiClient.getLocalAirQualityStatus();
      setStatus(resp);
      if (resp.available && resp.stations.length > 0) {
        setStation((prev) => prev || resp.stations[0].station);
        setTimestamp((prev) => prev || resp.stations[0].first_valid_timestamp || '');
      }
    } catch (err) {
      setError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  const loadSequence = async (targetStation: string, targetTs: string) => {
    setActionLoading(true);
    setError(null);
    try {
      const seq = await apiClient.getLocalAirQualitySequence(targetStation, targetTs);
      setStation(seq.station);
      setTimestamp(seq.issuance_timestamp);
      onSequenceLoaded(seq);
    } catch (err) {
      setError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      setActionLoading(false);
    }
  };

  const handleRandom = async () => {
    setActionLoading(true);
    setError(null);
    try {
      const seq = await apiClient.getLocalAirQualityRandom({
        station: station || undefined,
        split: splitFilter || undefined,
        require_observed_target: true,
      });
      setStation(seq.station);
      setTimestamp(seq.issuance_timestamp);
      onSequenceLoaded(seq);
    } catch (err) {
      setError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      setActionLoading(false);
    }
  };

  if (loading) {
    return <LoadingState message="Checking local Beijing PRSA historical archive..." />;
  }

  if (error && !status) {
    return (
      <ErrorState
        title="Unable to query local air quality dataset"
        error={error}
        onRetry={() => void loadStatus()}
      />
    );
  }

  if (!status || !status.available) {
    return (
      <LocalDatasetUnavailableCard
        title="Local Beijing Air Quality Archive Not Configured"
        envVar="ECOVISION_LOCAL_AIR_QUALITY_DIR"
        exampleValue="<path-to-prsa-raw-csvs>"
        message={
          status?.message ??
          'Set ECOVISION_LOCAL_AIR_QUALITY_DIR to enable local historical sequence browsing.'
        }
        extraNote={status?.historical_only_note}
        fallbackLabel="Switch to Historical Demo Mode"
        onFallback={onFallbackToDemo}
      />
    );
  }

  const activeStationMeta = status.stations.find((s) => s.station === station) ?? status.stations[0];

  return (
    <div data-testid="air-local-history-browser" className="space-y-4">
      <div className="rounded-xl border border-borderline bg-subtle p-3.5 space-y-1.5 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone="success">Historical Archive Ready</StatusBadge>
          <span className="font-medium text-ink">{status.station_count} Beijing stations</span>
          <span className="text-ink-muted">· exact 168-hour lookback auto-built server-side</span>
        </div>
        <p className="text-[11px] text-ink-muted leading-relaxed">{status.historical_only_note}</p>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <label className="space-y-1 text-xs">
          <span className="font-medium text-ink-secondary">Monitoring Station</span>
          <select
            aria-label="Local archive monitoring station"
            value={station}
            onChange={(e) => {
              const nextSt = e.target.value;
              setStation(nextSt);
              const meta = status.stations.find((s) => s.station === nextSt);
              if (meta?.first_valid_timestamp) setTimestamp(meta.first_valid_timestamp);
            }}
            className="eco-input w-full"
          >
            {status.stations.map((s) => (
              <option key={s.station} value={s.station}>
                {s.station} ({s.valid_sequence_count.toLocaleString()} valid hrs)
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1 text-xs">
          <span className="font-medium text-ink-secondary">Issuance Hour (Beijing UTC+8)</span>
          <input
            type="text"
            aria-label="Historical issuance timestamp"
            value={timestamp}
            onChange={(e) => setTimestamp(e.target.value)}
            placeholder="YYYY-MM-DD HH:00:00"
            className="eco-input w-full font-mono text-xs"
          />
          {activeStationMeta?.first_valid_timestamp && activeStationMeta?.last_valid_timestamp && (
            <span className="block text-[10px] text-ink-muted tabular-nums">
              Range: {activeStationMeta.first_valid_timestamp} to{' '}
              {activeStationMeta.last_valid_timestamp}
            </span>
          )}
        </label>

        <label className="space-y-1 text-xs">
          <span className="font-medium text-ink-secondary">Random Split Filter</span>
          <select
            aria-label="Filter random sequence by split"
            value={splitFilter}
            onChange={(e) => setSplitFilter(e.target.value as '' | DatasetSplitLabel)}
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
          disabled={actionLoading || !station || !timestamp.trim()}
          onClick={() => void loadSequence(station, timestamp.trim())}
          className="eco-btn-secondary py-2 px-3 text-xs"
        >
          <CalendarClock className="h-3.5 w-3.5" aria-hidden="true" />
          Load 168h Sequence
        </button>
        <button
          type="button"
          disabled={actionLoading}
          onClick={() => void handleRandom()}
          className="eco-btn-secondary py-2 px-3 text-xs"
        >
          <Shuffle className="h-3.5 w-3.5" aria-hidden="true" />
          Random Historical Sequence
        </button>
        {activeSequence && (
          <>
            <button
              type="button"
              disabled={actionLoading || !activeSequence.prev_timestamp}
              onClick={() =>
                activeSequence.prev_timestamp &&
                void loadSequence(activeSequence.station, activeSequence.prev_timestamp)
              }
              className="eco-btn-secondary py-2 px-2.5 text-xs"
            >
              <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
              Prev Hour
            </button>
            <button
              type="button"
              disabled={actionLoading || !activeSequence.next_timestamp}
              onClick={() =>
                activeSequence.next_timestamp &&
                void loadSequence(activeSequence.station, activeSequence.next_timestamp)
              }
              className="eco-btn-secondary py-2 px-2.5 text-xs"
            >
              Next Hour
              <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </>
        )}
      </div>

      {error && <ErrorState title="Could not load historical sequence" error={error} />}

      {activeSequence && (
        <div
          data-testid="air-selected-local-sequence"
          className="rounded-xl border border-border-strong bg-elevated/70 p-3.5 text-xs space-y-1.5"
        >
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold text-ink">{activeSequence.station}</span>
            <span className="font-mono text-ink-secondary">{activeSequence.issuance_timestamp}</span>
            <StatusBadge tone="neutral">Split: {activeSequence.split}</StatusBadge>
            <span className="text-[11px] text-ink-muted">
              Target hour: {activeSequence.target_timestamp} (held outside model input)
            </span>
          </div>
          <p className="text-[11px] text-ink-muted">
            Actual t+1h PM2.5:{' '}
            {activeSequence.has_observed_target && activeSequence.actual_next_hour_pm25 !== null
              ? `${activeSequence.actual_next_hour_pm25.toFixed(1)} µg/m³ (held separately for post-prediction comparison only)`
              : 'Not observed in archive'}
          </p>
        </div>
      )}
    </div>
  );
}
