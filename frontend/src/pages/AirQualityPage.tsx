import { AnimatePresence, motion } from 'framer-motion';
import {
  ChevronDown,
  ChevronUp,
  Clock,
  Download,
  FileUp,
  History,
  Play,
  RotateCcw,
  Wind,
} from 'lucide-react';
import { useEffect, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AirQualityLocalHistoryBrowser } from '../components/AirQualityLocalHistoryBrowser';
import { DatasetComparisonCard } from '../components/DatasetComparisonCard';
import { ExportResultBar } from '../components/ExportResultBar';
import { PageTransition } from '../components/PageTransition';
import { ErrorState, LoadingState } from '../components/StatePanels';
import { StatusBadge } from '../components/StatusBadge';
import { useToast } from '../contexts/ToastContext';
import { useWorkspace } from '../contexts/WorkspaceContext';
import { useAsyncData } from '../hooks/useAsyncData';
import { useChartTheme } from '../hooks/useChartTheme';
import { apiClient, ApiClientError } from '../services/apiClient';
import type {
  DatasetSplitLabel,
  LocalAirQualitySequenceResponse,
  RegressionHistoryItem,
  RegressionPredictRequest,
  RegressionPredictResponse,
} from '../types/api';
import {
  formatDurationMs,
  formatNumber,
  parseBeijingHourToEpochMs,
  parseRegressionHistory,
} from '../utils/formatters';
import { recordPrediction } from '../utils/predictionHistory';

type InputMode = 'demo' | 'local' | 'custom';

interface CurrentObsForm {
  station: string;
  timestamp: string;
  pm25: string;
  pm10: string;
  so2: string;
  no2: string;
  co: string;
  o3: string;
  temp: string;
  pres: string;
  dewp: string;
  rain: string;
  wspm: string;
  wd: string;
}

const POLLUTANT_FIELDS: Array<{ key: keyof CurrentObsForm; label: string; unit: string }> = [
  { key: 'pm25', label: 'PM2.5', unit: 'µg/m³' },
  { key: 'pm10', label: 'PM10', unit: 'µg/m³' },
  { key: 'so2', label: 'SO₂', unit: 'µg/m³' },
  { key: 'no2', label: 'NO₂', unit: 'µg/m³' },
  { key: 'co', label: 'CO', unit: 'µg/m³' },
  { key: 'o3', label: 'O₃', unit: 'µg/m³' },
];

const METEO_FIELDS: Array<{ key: keyof CurrentObsForm; label: string; unit: string }> = [
  { key: 'temp', label: 'Temperature', unit: '°C' },
  { key: 'pres', label: 'Pressure', unit: 'hPa' },
  { key: 'dewp', label: 'Dew Point', unit: '°C' },
  { key: 'rain', label: 'Precipitation', unit: 'mm' },
  { key: 'wspm', label: 'Wind Speed', unit: 'm/s' },
];

const ALL_NUMERIC_FIELDS = [...POLLUTANT_FIELDS, ...METEO_FIELDS];

const EMPTY_FORM: CurrentObsForm = {
  station: 'Aotizhongxin',
  timestamp: '2015-06-01 12:00:00',
  pm25: '',
  pm10: '',
  so2: '',
  no2: '',
  co: '',
  o3: '',
  temp: '',
  pres: '',
  dewp: '',
  rain: '',
  wspm: '',
  wd: '',
};

function parseFormNullableNumber(
  raw: string,
  label: string,
): { value: number | null; error: string | null } {
  const trimmed = raw.trim();
  if (trimmed === '') return { value: null, error: null };
  const num = Number(trimmed);
  if (!Number.isFinite(num)) {
    return { value: null, error: `${label} must be a finite number or left blank for missing.` };
  }
  return { value: num, error: null };
}

export function AirQualityPage() {
  const chartTheme = useChartTheme();
  const { openMethodology } = useWorkspace();
  const { pushToast } = useToast();

  const schemaQuery = useAsyncData((signal) => apiClient.getModelSchema('regression', signal), []);
  const examplesQuery = useAsyncData((signal) => apiClient.getRegressionExamples(signal), []);

  const [mode, setMode] = useState<InputMode>('demo');
  const [selectedDemoIdx, setSelectedDemoIdx] = useState(0);
  const [customForm, setCustomForm] = useState<CurrentObsForm>(EMPTY_FORM);
  const [historyText, setHistoryText] = useState('');
  const [parsedHistory, setParsedHistory] = useState<RegressionHistoryItem[] | null>(null);
  const [historyErrors, setHistoryErrors] = useState<string[]>([]);
  const [formError, setFormError] = useState<string | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<ApiClientError | Error | null>(null);
  const [result, setResult] = useState<RegressionPredictResponse | null>(null);
  const [showModelDetails, setShowModelDetails] = useState(false);
  const [activeLocalSeq, setActiveLocalSeq] = useState<LocalAirQualitySequenceResponse | null>(null);
  const [resultRef, setResultRef] = useState<{
    referencePrediction: number | null;
    observedNextHour: number | null;
    sourceLabel: string;
    recordId: string;
    split: DatasetSplitLabel;
    splitNote?: string;
    isCustom: boolean;
  } | null>(null);

  const requestSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  const cancelInFlight = () => {
    requestSeqRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    setPredicting(false);
  };

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const examples = examplesQuery.data?.examples ?? [];
  const selectedDemo = examples[selectedDemoIdx] ?? null;

  useEffect(() => {
    const stations = schemaQuery.data?.extra.stations;
    if (stations && stations.length > 0 && !stations.includes(customForm.station)) {
      setCustomForm((prev) => ({ ...prev, station: stations[0] }));
    }
  }, [schemaQuery.data, customForm.station]);

  const handleValidateHistory = () => {
    const parsed = parseRegressionHistory(historyText, customForm.timestamp);
    setHistoryErrors(parsed.errors);
    if (parsed.errors.length === 0) {
      setParsedHistory(parsed.items);
      pushToast('168-hour history validated cleanly', 'success');
    } else {
      setParsedHistory(null);
    }
  };

  const handleHistoryFile = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (file.size > 1024 * 1024) {
      setHistoryErrors(['History file exceeds 1 MiB.']);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const content = typeof reader.result === 'string' ? reader.result : '';
      // Support importing a full RegressionPredictRequest JSON payload (without target leakage).
      if (file.name.toLowerCase().endsWith('.json') && content.trim().startsWith('{')) {
        try {
          const obj = JSON.parse(content) as Record<string, unknown>;
          if (obj && typeof obj === 'object' && Array.isArray(obj.history)) {
            const forbidden = ['target_pm25_next_hour', 'actual_next_hour_pm25', 'observed_pm25_next_hour_ug_m3'];
            const leaked = forbidden.filter((k) => k in obj);
            if (leaked.length > 0) {
              setHistoryErrors([`Rejected JSON containing target/future key(s): ${leaked.join(', ')}. Remove targets before importing.`]);
              setParsedHistory(null);
              return;
            }
            const nextTs = typeof obj.timestamp === 'string' ? obj.timestamp : customForm.timestamp;
            const serializedHist = JSON.stringify(obj.history, null, 2);
            setCustomForm((prev) => ({
              station: typeof obj.station === 'string' ? obj.station : prev.station,
              timestamp: nextTs,
              pm25: obj.pm25 === null || obj.pm25 === undefined ? '' : String(obj.pm25),
              pm10: obj.pm10 === null || obj.pm10 === undefined ? '' : String(obj.pm10),
              so2: obj.so2 === null || obj.so2 === undefined ? '' : String(obj.so2),
              no2: obj.no2 === null || obj.no2 === undefined ? '' : String(obj.no2),
              co: obj.co === null || obj.co === undefined ? '' : String(obj.co),
              o3: obj.o3 === null || obj.o3 === undefined ? '' : String(obj.o3),
              temp: obj.temp === null || obj.temp === undefined ? '' : String(obj.temp),
              pres: obj.pres === null || obj.pres === undefined ? '' : String(obj.pres),
              dewp: obj.dewp === null || obj.dewp === undefined ? '' : String(obj.dewp),
              rain: obj.rain === null || obj.rain === undefined ? '' : String(obj.rain),
              wspm: obj.wspm === null || obj.wspm === undefined ? '' : String(obj.wspm),
              wd: typeof obj.wd === 'string' ? obj.wd : '',
            }));
            setHistoryText(serializedHist);
            const parsed = parseRegressionHistory(serializedHist, nextTs);
            setHistoryErrors(parsed.errors);
            setParsedHistory(parsed.errors.length === 0 ? parsed.items : null);
            return;
          }
        } catch {
          // Fall through to standard history parser for error reporting.
        }
      }
      setHistoryText(content);
      const parsed = parseRegressionHistory(content, customForm.timestamp);
      setHistoryErrors(parsed.errors);
      setParsedHistory(parsed.errors.length === 0 ? parsed.items : null);
    };
    reader.onerror = () => {
      setHistoryErrors(['Failed to read the selected history file.']);
    };
    reader.readAsText(file);
  };

  const saveHistory = (response: RegressionPredictResponse, observed: number | null) => {
    recordPrediction({
      project: 'regression',
      route: '/air-quality',
      title: 'Air Quality Forecast',
      headline: `${formatNumber(response.prediction, 2)} µg/m³`,
      detail: `${response.station} · Forecast ${response.forecast_timestamp} (${response.timezone})`,
      modelName: response.model_name,
      elapsedMs: response.elapsed_ms,
      exportData: {
        station: response.station,
        issuance_timestamp: response.issuance_timestamp,
        forecast_timestamp: response.forecast_timestamp,
        timezone: response.timezone,
        predicted_pm25_ug_m3: response.prediction,
        observed_pm25_ug_m3: observed,
        prediction_error_ug_m3: observed !== null ? response.prediction - observed : null,
        model_name: response.model_name,
        elapsed_ms: response.elapsed_ms,
      },
    });
  };

  const handleDemoSubmit = async () => {
    if (!selectedDemo) return;
    cancelInFlight();
    const requestId = requestSeqRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setPredicting(true);
    setPredictError(null);
    setFormError(null);
    try {
      const response = await apiClient.predictRegression(selectedDemo.input, controller.signal);
      if (requestId !== requestSeqRef.current) return;
      const observed =
        typeof selectedDemo.observed_pm25_next_hour_ug_m3 === 'number'
          ? selectedDemo.observed_pm25_next_hour_ug_m3
          : null;
      setResult(response);
      setResultRef({
        referencePrediction:
          typeof selectedDemo.reference_prediction_ug_m3 === 'number'
            ? selectedDemo.reference_prediction_ug_m3
            : null,
        observedNextHour: observed,
        sourceLabel: 'Historical Demo Example',
        recordId: selectedDemo.example_id,
        split: 'unknown',
        splitNote: 'Reference example from results/regression/demo_inputs.json.',
        isCustom: false,
      });
      saveHistory(response, observed);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (requestId !== requestSeqRef.current) return;
      setPredictError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      if (requestId === requestSeqRef.current) {
        abortRef.current = null;
        setPredicting(false);
      }
    }
  };

  const handleLocalSubmit = async () => {
    if (!activeLocalSeq) return;
    cancelInFlight();
    const requestId = requestSeqRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setPredicting(true);
    setPredictError(null);
    setFormError(null);
    try {
      // Strictly send only input (t and t-168h..t-1h); actual_next_hour_pm25 is never sent.
      const response = await apiClient.predictRegression(activeLocalSeq.input, controller.signal);
      if (requestId !== requestSeqRef.current) return;
      const observed = activeLocalSeq.has_observed_target
        ? activeLocalSeq.actual_next_hour_pm25
        : null;
      setResult(response);
      setResultRef({
        referencePrediction: null,
        observedNextHour: observed,
        sourceLabel: activeLocalSeq.dataset_name,
        recordId: activeLocalSeq.record_id,
        split: activeLocalSeq.split,
        splitNote: activeLocalSeq.split_note,
        isCustom: false,
      });
      saveHistory(response, observed);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (requestId !== requestSeqRef.current) return;
      setPredictError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      if (requestId === requestSeqRef.current) {
        abortRef.current = null;
        setPredicting(false);
      }
    }
  };

  const handleCustomSubmit = async (event: FormEvent) => {
    event.preventDefault();
    cancelInFlight();
    setPredictError(null);
    setFormError(null);

    const ts = customForm.timestamp.trim();
    if (!ts) {
      setFormError('Beijing-local issuance timestamp is required.');
      return;
    }
    const issuanceMs = parseBeijingHourToEpochMs(ts);
    if (issuanceMs === null || issuanceMs % 3_600_000 !== 0) {
      setFormError(
        'Issuance timestamp must be a valid exact hour in Beijing local time (YYYY-MM-DD HH:00:00, UTC+8).',
      );
      return;
    }

    const parsed = parseRegressionHistory(historyText, ts);
    setHistoryErrors(parsed.errors);
    if (parsed.errors.length > 0) {
      setParsedHistory(null);
      setFormError('Fix the 168-hour history validation errors before predicting.');
      return;
    }
    setParsedHistory(parsed.items);

    const payloadNumeric: Record<string, number | null> = {};
    for (const field of ALL_NUMERIC_FIELDS) {
      const { value, error } = parseFormNullableNumber(customForm[field.key], field.label);
      if (error) {
        setFormError(error);
        return;
      }
      payloadNumeric[field.key] = value;
    }

    const payload: RegressionPredictRequest = {
      station: customForm.station,
      timestamp: ts,
      pm25: payloadNumeric.pm25,
      pm10: payloadNumeric.pm10,
      so2: payloadNumeric.so2,
      no2: payloadNumeric.no2,
      co: payloadNumeric.co,
      o3: payloadNumeric.o3,
      temp: payloadNumeric.temp,
      pres: payloadNumeric.pres,
      dewp: payloadNumeric.dewp,
      rain: payloadNumeric.rain,
      wspm: payloadNumeric.wspm,
      wd: customForm.wd.trim() === '' ? null : customForm.wd.trim(),
      history: parsed.items,
    };

    const requestId = requestSeqRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setPredicting(true);
    try {
      const response = await apiClient.predictRegression(payload, controller.signal);
      if (requestId !== requestSeqRef.current) return;
      setResult(response);
      setResultRef({
        referencePrediction: null,
        observedNextHour: null,
        sourceLabel: 'Custom Observation',
        recordId: `${response.station}:${response.issuance_timestamp}`,
        split: 'unknown',
        splitNote: 'Custom input has no verified split membership or ground truth.',
        isCustom: true,
      });
      saveHistory(response, null);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (requestId !== requestSeqRef.current) return;
      setPredictError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      if (requestId === requestSeqRef.current) {
        abortRef.current = null;
        setPredicting(false);
      }
    }
  };

  if (schemaQuery.loading || examplesQuery.loading) {
    return <LoadingState message="Loading air quality schema and historical sequences..." />;
  }

  if (schemaQuery.error || examplesQuery.error) {
    return (
      <ErrorState
        title="Unable to load air quality workspace"
        error={(schemaQuery.error || examplesQuery.error)!}
        onRetry={() => {
          schemaQuery.reload();
          examplesQuery.reload();
        }}
      />
    );
  }

  const stations = schemaQuery.data?.extra.stations ?? [];
  const windDirections = (schemaQuery.data?.extra.wind_directions ?? []).filter(
    (wd): wd is string => typeof wd === 'string',
  );

  const demoChartData = (selectedDemo?.input.history ?? []).map((row) => ({
    label: row.timestamp.slice(5, 16),
    pm25: row.pm25,
    pm10: row.pm10,
  }));

  const observedNext = resultRef?.observedNextHour ?? null;
  const predictionError =
    result && observedNext !== null ? result.prediction - observedNext : null;

  const exportPayload: Record<string, unknown> | null = result
    ? {
        station: result.station,
        issuance_timestamp: result.issuance_timestamp,
        forecast_timestamp: result.forecast_timestamp,
        timezone: result.timezone,
        horizon_hours: result.horizon_hours,
        predicted_pm25_ug_m3: result.prediction,
        observed_pm25_ug_m3: observedNext,
        prediction_error_ug_m3: predictionError,
        model_name: result.model_name,
        elapsed_ms: result.elapsed_ms,
      }
    : null;

  return (
    <PageTransition>
      {/* Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div className="space-y-2 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge tone="gold">Historical Forecast</StatusBadge>
            <StatusBadge tone="neutral">Beijing UTC+8 · t + 1h</StatusBadge>
          </div>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Air Quality Intelligence
          </h1>
          <p className="text-sm text-ink-secondary max-w-2xl">
            Next-hour PM2.5 forecasting from 168-hour Beijing historical sequences.{' '}
            <button
              type="button"
              onClick={() => openMethodology('air')}
              className="text-accent hover:underline font-medium"
            >
              Scope &amp; methodology
            </button>
          </p>
        </div>

        <div className="inline-flex flex-wrap max-w-full rounded-xl border border-borderline bg-surface p-1 shadow-card self-start">
          <button
            type="button"
            onClick={() => {
              cancelInFlight();
              setMode('demo');
              setPredictError(null);
              setFormError(null);
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
              mode === 'demo'
                ? 'bg-primary text-primary-ink'
                : 'text-ink-secondary hover:bg-elevated hover:text-ink'
            }`}
          >
            <History className="h-3.5 w-3.5" aria-hidden="true" />
            Historical Demo Mode
          </button>
          <button
            type="button"
            onClick={() => {
              cancelInFlight();
              setMode('local');
              setPredictError(null);
              setFormError(null);
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
              mode === 'local'
                ? 'bg-primary text-primary-ink'
                : 'text-ink-secondary hover:bg-elevated hover:text-ink'
            }`}
          >
            <History className="h-3.5 w-3.5" aria-hidden="true" />
            Browse Local History
          </button>
          <button
            type="button"
            onClick={() => {
              cancelInFlight();
              setMode('custom');
              setPredictError(null);
              setFormError(null);
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
              mode === 'custom'
                ? 'bg-primary text-primary-ink'
                : 'text-ink-secondary hover:bg-elevated hover:text-ink'
            }`}
          >
            <Wind className="h-3.5 w-3.5" aria-hidden="true" />
            Custom Observation
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3 xl:items-start">
        {/* Left: Workflow */}
        <div className="xl:col-span-2 space-y-5">
          {mode === 'demo' ? (
            <div className="eco-card p-5 space-y-5">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
                <div className="flex-1 min-w-0">
                  <label htmlFor="demo-selector" className="eco-label">
                    Historical Example Sequence
                  </label>
                  <select
                    id="demo-selector"
                    value={selectedDemoIdx}
                    onChange={(e) => {
                      cancelInFlight();
                      setSelectedDemoIdx(Number(e.target.value));
                      setResult(null);
                      setResultRef(null);
                      setPredictError(null);
                    }}
                    className="eco-input"
                  >
                    {examples.map((ex, idx) => (
                      <option key={ex.example_id} value={idx}>
                        {ex.station} · {ex.timestamp} (UTC+8, {ex.history_length}h)
                      </option>
                    ))}
                  </select>
                </div>
                <button
                  type="button"
                  onClick={handleDemoSubmit}
                  disabled={!selectedDemo || predicting}
                  className="eco-btn-primary shrink-0"
                >
                  <Play className="h-4 w-4" aria-hidden="true" />
                  {predicting ? 'Forecasting...' : 'Run Forecast'}
                </button>
              </div>

              {selectedDemo && (
                <>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
                    <div className="rounded-xl bg-subtle border border-borderline p-3">
                      <div className="text-ink-muted">Station</div>
                      <div className="font-semibold text-ink mt-1 truncate">{selectedDemo.station}</div>
                    </div>
                    <div className="rounded-xl bg-subtle border border-borderline p-3 sm:col-span-2">
                      <div className="text-ink-muted">Issuance Timestamp (UTC+8)</div>
                      <div className="font-semibold text-ink mt-1 font-mono tabular-nums">
                        {selectedDemo.timestamp}
                      </div>
                    </div>
                    <div className="rounded-xl bg-subtle border border-borderline p-3">
                      <div className="text-ink-muted">History Window</div>
                      <div className="font-semibold text-accent mt-1 tabular-nums">
                        {selectedDemo.history_length} / 168 h
                      </div>
                    </div>
                  </div>

                  <div>
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                      <h2 className="text-xs font-semibold uppercase tracking-wide text-ink-secondary">
                        Trailing 168-Hour PM2.5 &amp; PM10 History
                      </h2>
                      <span className="text-[11px] text-ink-muted">Unjoined gaps reflect missing hours</span>
                    </div>
                    <div className="h-64 w-full rounded-xl border border-borderline bg-subtle p-3">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={demoChartData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} vertical={false} />
                          <XAxis
                            dataKey="label"
                            tick={{ fontSize: 10, fill: chartTheme.axis }}
                            axisLine={{ stroke: chartTheme.grid }}
                            tickLine={false}
                            interval={23}
                          />
                          <YAxis
                            tick={{ fontSize: 11, fill: chartTheme.axis }}
                            axisLine={false}
                            tickLine={false}
                            unit=" µg"
                            width={54}
                          />
                          <Tooltip
                            contentStyle={chartTheme.tooltipStyle}
                            labelStyle={chartTheme.tooltipLabelStyle}
                            itemStyle={chartTheme.tooltipItemStyle}
                          />
                          <Legend
                            formatter={(value: string) => (
                              <span style={{ color: chartTheme.legendText, fontSize: '12px', fontWeight: 500 }}>
                                {value}
                              </span>
                            )}
                            wrapperStyle={{ paddingTop: '6px' }}
                          />
                          <Line
                            type="monotone"
                            dataKey="pm25"
                            name="PM2.5 (µg/m³)"
                            stroke={chartTheme.series1}
                            strokeWidth={2}
                            dot={false}
                            connectNulls={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="pm10"
                            name="PM10 (µg/m³)"
                            stroke={chartTheme.series3}
                            strokeWidth={1.7}
                            dot={false}
                            connectNulls={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    <div className="rounded-xl border border-borderline bg-subtle p-3.5 space-y-2.5">
                      <h3 className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
                        Pollutant Readings at t
                      </h3>
                      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 text-xs">
                        {POLLUTANT_FIELDS.map(({ key, label, unit }) => {
                          const val = selectedDemo.input[key as keyof RegressionPredictRequest];
                          return (
                            <div key={key} className="rounded-lg border border-borderline bg-surface px-2.5 py-2">
                              <span className="text-ink-muted">{label}</span>
                              <div className="font-semibold text-ink tabular-nums mt-0.5">
                                {typeof val === 'number' ? `${formatNumber(val, 1)} ${unit}` : 'Missing'}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    <div className="rounded-xl border border-borderline bg-subtle p-3.5 space-y-2.5">
                      <h3 className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
                        Meteorology at t
                      </h3>
                      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 text-xs">
                        {METEO_FIELDS.map(({ key, label, unit }) => {
                          const val = selectedDemo.input[key as keyof RegressionPredictRequest];
                          return (
                            <div key={key} className="rounded-lg border border-borderline bg-surface px-2.5 py-2">
                              <span className="text-ink-muted">{label}</span>
                              <div className="font-semibold text-ink tabular-nums mt-0.5">
                                {typeof val === 'number' ? `${formatNumber(val, 1)} ${unit}` : 'Missing'}
                              </div>
                            </div>
                          );
                        })}
                        <div className="rounded-lg border border-borderline bg-surface px-2.5 py-2">
                          <span className="text-ink-muted">Wind Dir</span>
                          <div className="font-semibold text-ink mt-0.5">
                            {selectedDemo.input.wd ?? 'Missing'}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          ) : mode === 'local' ? (
            <div className="eco-card p-5 space-y-5">
              <AirQualityLocalHistoryBrowser
                activeSequence={activeLocalSeq}
                onSequenceLoaded={(seq) => {
                  cancelInFlight();
                  setActiveLocalSeq(seq);
                  setResult(null);
                  setResultRef(null);
                  setPredictError(null);
                }}
                onFallbackToDemo={() => setMode('demo')}
              />
              {activeLocalSeq && (
                <div className="space-y-4 border-t border-borderline pt-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="text-xs font-semibold uppercase tracking-wide text-ink-secondary">
                      Constructed 168-Hour Preceding Sequence (t−168h to t−1h)
                    </h2>
                    <button
                      type="button"
                      disabled={predicting}
                      onClick={() => void handleLocalSubmit()}
                      className="eco-btn-primary py-2 px-3.5 text-xs"
                    >
                      <Play className="h-3.5 w-3.5" aria-hidden="true" />
                      {predicting ? 'Forecasting...' : 'Run Forecast'}
                    </button>
                  </div>
                  <div className="h-56 w-full rounded-xl border border-borderline bg-subtle p-3">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart
                        data={activeLocalSeq.input.history.map((item) => ({
                          hour: item.timestamp.slice(5, 13),
                          pm25: item.pm25,
                          pm10: item.pm10,
                        }))}
                        margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
                      >
                        <CartesianGrid stroke={chartTheme.grid} strokeDasharray="3 3" />
                        <XAxis
                          dataKey="hour"
                          tick={{ fill: chartTheme.axis, fontSize: 10 }}
                          minTickGap={24}
                        />
                        <YAxis tick={{ fill: chartTheme.axis, fontSize: 10 }} />
                        <Tooltip
                          contentStyle={chartTheme.tooltipStyle}
                          labelStyle={chartTheme.tooltipLabelStyle}
                          itemStyle={chartTheme.tooltipItemStyle}
                        />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Line type="monotone" dataKey="pm25" name="PM2.5" stroke={chartTheme.series1} dot={false} strokeWidth={2} connectNulls={false} />
                        <Line type="monotone" dataKey="pm10" name="PM10" stroke={chartTheme.series3} dot={false} strokeWidth={1.6} connectNulls={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <form onSubmit={handleCustomSubmit} className="eco-card p-5 space-y-5" noValidate>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <label htmlFor="reg-station" className="eco-label">
                    Monitoring Station
                  </label>
                  <select
                    id="reg-station"
                    className="eco-input"
                    value={customForm.station}
                    onChange={(e) => setCustomForm((prev) => ({ ...prev, station: e.target.value }))}
                  >
                    {stations.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label htmlFor="reg-timestamp" className="eco-label">
                    Issuance Timestamp t (Beijing UTC+8)
                  </label>
                  <input
                    id="reg-timestamp"
                    type="text"
                    placeholder="YYYY-MM-DD HH:MM:SS"
                    className="eco-input font-mono"
                    value={customForm.timestamp}
                    onChange={(e) => setCustomForm((prev) => ({ ...prev, timestamp: e.target.value }))}
                  />
                </div>
              </div>

              <div className="rounded-xl border border-borderline bg-subtle p-4 space-y-3">
                <h2 className="text-xs font-semibold uppercase tracking-wide text-ink-secondary">
                  Pollutant Measurements (blank = missing)
                </h2>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                  {POLLUTANT_FIELDS.map(({ key, label, unit }) => (
                    <div key={key}>
                      <label htmlFor={`reg-${key}`} className="block text-xs font-medium text-ink-secondary mb-1">
                        {label} <span className="text-ink-muted">({unit})</span>
                      </label>
                      <input
                        id={`reg-${key}`}
                        type="text"
                        inputMode="decimal"
                        placeholder="null"
                        className="eco-input tabular-nums"
                        value={customForm[key]}
                        onChange={(e) => setCustomForm((prev) => ({ ...prev, [key]: e.target.value }))}
                      />
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-xl border border-borderline bg-subtle p-4 space-y-3">
                <h2 className="text-xs font-semibold uppercase tracking-wide text-ink-secondary">
                  Meteorological Conditions (blank = missing)
                </h2>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                  {METEO_FIELDS.map(({ key, label, unit }) => (
                    <div key={key}>
                      <label htmlFor={`reg-${key}`} className="block text-xs font-medium text-ink-secondary mb-1">
                        {label} <span className="text-ink-muted">({unit})</span>
                      </label>
                      <input
                        id={`reg-${key}`}
                        type="text"
                        inputMode="decimal"
                        placeholder="null"
                        className="eco-input tabular-nums"
                        value={customForm[key]}
                        onChange={(e) => setCustomForm((prev) => ({ ...prev, [key]: e.target.value }))}
                      />
                    </div>
                  ))}
                  <div>
                    <label htmlFor="reg-wd" className="block text-xs font-medium text-ink-secondary mb-1">
                      Wind Direction
                    </label>
                    <select
                      id="reg-wd"
                      className="eco-input"
                      value={customForm.wd}
                      onChange={(e) => setCustomForm((prev) => ({ ...prev, wd: e.target.value }))}
                    >
                      <option value="">Missing (null)</option>
                      {windDirections.map((wd) => (
                        <option key={wd} value={wd}>
                          {wd}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>

              <div className="space-y-2.5 border-t border-borderline pt-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label htmlFor="reg-history" className="eco-label mb-0">
                    168-Hour Preceding History (CSV / JSON)
                  </label>
                  <div className="flex flex-wrap items-center gap-2">
                    <a
                      href={apiClient.getTemplateDownloadUrl('regression', 'csv')}
                      download
                      className="inline-flex items-center gap-1 rounded-lg border border-borderline bg-subtle px-2.5 py-1.5 text-xs text-ink-secondary hover:text-ink"
                    >
                      <Download className="h-3.5 w-3.5" aria-hidden="true" />
                      CSV Template
                    </a>
                    <a
                      href={apiClient.getTemplateDownloadUrl('regression', 'json')}
                      download
                      className="inline-flex items-center gap-1 rounded-lg border border-borderline bg-subtle px-2.5 py-1.5 text-xs text-ink-secondary hover:text-ink"
                    >
                      <Download className="h-3.5 w-3.5" aria-hidden="true" />
                      JSON Template
                    </a>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-border-strong bg-elevated px-3 py-1.5 text-xs font-medium text-ink hover:border-accent">
                      <FileUp className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                      Import CSV / JSON
                      <input
                        type="file"
                        accept=".csv,.json,text/csv,application/json"
                        className="sr-only"
                        onChange={handleHistoryFile}
                      />
                    </label>
                  </div>
                </div>
                <textarea
                  id="reg-history"
                  rows={6}
                  className="eco-input font-mono text-xs"
                  placeholder={`timestamp,pm25,pm10\n2015-05-25 12:00:00,127,172\n...\n(exactly 168 consecutive Beijing UTC+8 hours ending 1h before t)`}
                  value={historyText}
                  onChange={(e) => setHistoryText(e.target.value)}
                />
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={handleValidateHistory}
                    className="eco-btn-secondary py-1.5 px-3 text-xs"
                  >
                    Validate History
                  </button>
                  {parsedHistory && historyErrors.length === 0 ? (
                    <StatusBadge tone="success">168/168 consecutive hours verified</StatusBadge>
                  ) : historyErrors.length > 0 ? (
                    <StatusBadge tone="danger">{historyErrors.length} validation issue(s)</StatusBadge>
                  ) : (
                    <StatusBadge tone="neutral">Awaiting 168-hour history</StatusBadge>
                  )}
                </div>
                {historyErrors.length > 0 && (
                  <div
                    role="alert"
                    className="rounded-xl border border-danger/35 bg-danger-soft p-3 text-xs text-ink space-y-1"
                  >
                    <div className="font-semibold text-danger">History validation errors:</div>
                    <ul className="list-disc pl-4 space-y-0.5 text-ink-secondary">
                      {historyErrors.slice(0, 6).map((err, i) => (
                        <li key={i}>{err}</li>
                      ))}
                    </ul>
                    {historyErrors.length > 6 && (
                      <div className="text-[11px] italic text-ink-muted">
                        ...and {historyErrors.length - 6} more errors.
                      </div>
                    )}
                  </div>
                )}
              </div>

              {formError && <ErrorState title="Form validation error" error={formError} />}

              <div className="flex flex-wrap items-center gap-3 pt-1">
                <button type="submit" disabled={predicting} className="eco-btn-primary">
                  <Play className="h-4 w-4" aria-hidden="true" />
                  {predicting ? 'Forecasting...' : 'Predict Next-Hour PM2.5'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    cancelInFlight();
                    setCustomForm(EMPTY_FORM);
                    setHistoryText('');
                    setParsedHistory(null);
                    setHistoryErrors([]);
                    setFormError(null);
                    setPredictError(null);
                    setResult(null);
                    setResultRef(null);
                  }}
                  className="eco-btn-secondary"
                >
                  <RotateCcw className="h-4 w-4" aria-hidden="true" />
                  Reset
                </button>
              </div>
            </form>
          )}
        </div>

        {/* Right: Forecast Result Panel */}
        <aside className="space-y-4">
          <div className="eco-card p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-ink">Forecast Result</h2>
              {result && <StatusBadge tone="success">Completed</StatusBadge>}
            </div>

            {predictError && <ErrorState title="Prediction failed" error={predictError} />}

            {predicting && (
              <div role="status" aria-live="polite" className="rounded-xl border border-borderline bg-subtle p-6 space-y-3">
                <div className="h-3 w-28 mx-auto rounded eco-skeleton" />
                <div className="h-10 w-36 mx-auto rounded eco-skeleton" />
                <div className="h-3 w-44 mx-auto rounded eco-skeleton" />
              </div>
            )}

            {!predicting && !result && !predictError && (
              <div className="rounded-xl border border-dashed border-border-strong bg-subtle px-4 py-12 text-center text-xs text-ink-muted leading-relaxed">
                <Wind className="mx-auto mb-2.5 h-6 w-6 text-ink-muted" aria-hidden="true" />
                Select a historical example or validate a 168-hour sequence to generate a next-hour
                PM2.5 forecast.
              </div>
            )}

            <AnimatePresence mode="wait">
              {!predicting && result && (
                <motion.div
                  key={`${result.station}-${result.issuance_timestamp}-${result.prediction}`}
                  initial={{ opacity: 0, y: 10, scale: 0.98 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
                  className="space-y-4"
                >
                  <div className="rounded-xl border border-primary/35 bg-primary-soft p-5 text-center">
                    <div className="text-[11px] font-semibold uppercase tracking-widest text-accent">
                      Forecast PM2.5 (t + 1h)
                    </div>
                    <div
                      data-testid="regression-prediction-value"
                      className="mt-1.5 text-4xl font-semibold text-ink tabular-nums tracking-tight"
                    >
                      {formatNumber(result.prediction, 2)}
                      <span className="ml-1.5 text-sm font-medium text-ink-secondary">µg/m³</span>
                    </div>
                    <div className="mt-1.5 text-[11px] text-ink-secondary">
                      {result.station} · {result.forecast_timestamp} ({result.timezone})
                    </div>
                  </div>

                  {observedNext !== null && (
                    <div className="grid grid-cols-2 items-stretch gap-2.5 text-xs">
                      <div className="flex flex-col justify-between rounded-xl border border-borderline bg-subtle p-3">
                        <div className="text-ink-muted">Observed (t + 1h)</div>
                        <div className="mt-1 text-base font-semibold text-ink tabular-nums whitespace-nowrap">
                          {formatNumber(observedNext, 2)}{' '}
                          <span className="text-xs font-normal text-ink-secondary">µg/m³</span>
                        </div>
                        <div className="mt-1 text-[11px] text-ink-muted">Actual reading</div>
                      </div>
                      <div className="flex flex-col justify-between rounded-xl border border-borderline bg-subtle p-3">
                        <div className="text-ink-muted">Signed Error</div>
                        <div className="mt-1 text-base font-semibold text-gold tabular-nums whitespace-nowrap">
                          {predictionError !== null ? (
                            <>
                              {predictionError >= 0 ? '+' : '−'}
                              {formatNumber(Math.abs(predictionError), 2)}{' '}
                              <span className="text-xs font-normal text-ink-secondary">µg/m³</span>
                            </>
                          ) : (
                            '—'
                          )}
                        </div>
                        <div className="mt-1 text-[11px] text-ink-muted">Predicted − observed</div>
                      </div>
                    </div>
                  )}

                  <dl className="space-y-2 text-xs">
                    <div className="flex justify-between gap-2 border-b border-borderline pb-1.5">
                      <dt className="text-ink-muted">Issuance (t)</dt>
                      <dd className="font-mono text-ink tabular-nums">{result.issuance_timestamp}</dd>
                    </div>
                    <div className="flex justify-between gap-2 border-b border-borderline pb-1.5">
                      <dt className="text-ink-muted inline-flex items-center gap-1">
                        <Clock className="h-3 w-3" aria-hidden="true" /> Duration
                      </dt>
                      <dd className="font-mono text-ink tabular-nums">
                        {formatDurationMs(result.elapsed_ms)}
                      </dd>
                    </div>
                  </dl>

                  <div>
                    <button
                      type="button"
                      onClick={() => setShowModelDetails((prev) => !prev)}
                      className="flex w-full items-center justify-between rounded-lg border border-borderline bg-subtle px-3 py-2 text-xs font-medium text-ink-secondary hover:text-ink"
                      aria-expanded={showModelDetails}
                    >
                      <span>Model details</span>
                      {showModelDetails ? (
                        <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                      )}
                    </button>
                    {showModelDetails && (
                      <div className="mt-2 rounded-lg border border-borderline bg-subtle p-3 space-y-1.5 text-[11px] text-ink-secondary">
                        <div className="flex justify-between gap-2">
                          <span className="text-ink-muted">Model</span>
                          <span className="font-medium text-ink">{result.model_name}</span>
                        </div>
                        <div className="flex justify-between gap-2">
                          <span className="text-ink-muted">History used</span>
                          <span className="tabular-nums text-ink">{result.history_hours_used} h</span>
                        </div>
                        {resultRef?.referencePrediction !== null &&
                          resultRef?.referencePrediction !== undefined && (
                            <div className="flex justify-between gap-2">
                              <span className="text-ink-muted">Reference check</span>
                              <span className="font-mono tabular-nums text-ink">
                                {formatNumber(resultRef.referencePrediction, 2)} µg/m³
                              </span>
                            </div>
                          )}
                      </div>
                    )}
                  </div>

                  {exportPayload && (
                    <ExportResultBar
                      filenameBase={`ecovision-air-quality-${result.station.toLowerCase()}`}
                      data={exportPayload}
                    />
                  )}

                  <DatasetComparisonCard
                    task="regression"
                    sourceLabel={resultRef?.sourceLabel ?? 'Custom Observation'}
                    recordId={
                      resultRef?.recordId ?? `${result.station}:${result.issuance_timestamp}`
                    }
                    split={resultRef?.split ?? 'unknown'}
                    splitNote={resultRef?.splitNote}
                    predictionLabel={`${formatNumber(result.prediction, 2)} ${result.units}`}
                    actualValue={observedNext}
                    predictedValue={result.prediction}
                    unit={result.units}
                    elapsedMs={result.elapsed_ms}
                    hasGroundTruth={observedNext !== null && !resultRef?.isCustom}
                    isCustomInput={Boolean(resultRef?.isCustom)}
                  />
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </aside>
      </div>
    </PageTransition>
  );
}
