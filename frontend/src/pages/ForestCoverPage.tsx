import { AnimatePresence, motion } from 'framer-motion';
import { Clock, Play, RotateCcw, Search, TreePine } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { DatasetComparisonCard } from '../components/DatasetComparisonCard';
import { ExportResultBar } from '../components/ExportResultBar';
import { ForestCoverLocalDatasetBar } from '../components/ForestCoverLocalDatasetBar';
import { PageTransition } from '../components/PageTransition';
import { ErrorState, LoadingState } from '../components/StatePanels';
import { StatusBadge } from '../components/StatusBadge';
import { useWorkspace } from '../contexts/WorkspaceContext';
import { useAsyncData } from '../hooks/useAsyncData';
import { apiClient, ApiClientError } from '../services/apiClient';
import type {
  ClassificationPredictRequest,
  ClassificationPredictResponse,
  ContinuousFeatureSpec,
  LocalForestRecordResponse,
} from '../types/api';
import { formatDurationMs, formatPercent } from '../utils/formatters';
import { recordPrediction } from '../utils/predictionHistory';

const CONTINUOUS_KEYS: Array<keyof ClassificationPredictRequest> = [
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
];

const FEATURE_GROUPS: Array<{ title: string; keys: Array<keyof ClassificationPredictRequest> }> = [
  { title: 'Elevation & Terrain', keys: ['Elevation', 'Aspect', 'Slope'] },
  {
    title: 'Hydrology & Roadways',
    keys: [
      'Horizontal_Distance_To_Hydrology',
      'Vertical_Distance_To_Hydrology',
      'Horizontal_Distance_To_Roadways',
    ],
  },
  {
    title: 'Solar Hillshade & Fire Points',
    keys: [
      'Hillshade_9am',
      'Hillshade_Noon',
      'Hillshade_3pm',
      'Horizontal_Distance_To_Fire_Points',
    ],
  },
];

function createEmptyValues(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const key of CONTINUOUS_KEYS) out[key] = '';
  out.Wilderness_Area = '1';
  out.Soil_Type = '1';
  return out;
}

export function ForestCoverPage() {
  const { openMethodology } = useWorkspace();
  const schemaQuery = useAsyncData((signal) => apiClient.getModelSchema('classification', signal), []);
  const examplesQuery = useAsyncData((signal) => apiClient.getClassificationExamples(signal), []);

  const [values, setValues] = useState<Record<string, string>>(createEmptyValues);
  const [soilSearch, setSoilSearch] = useState('');
  const [formError, setFormError] = useState<string | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<ApiClientError | Error | null>(null);
  const [result, setResult] = useState<ClassificationPredictResponse | null>(null);
  const [activeLocalRecord, setActiveLocalRecord] = useState<LocalForestRecordResponse | null>(null);
  const [initialized, setInitialized] = useState(false);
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

  const examples = useMemo(() => examplesQuery.data?.examples ?? [], [examplesQuery.data]);

  const applyExample = (idx: number) => {
    const ex = examples[idx];
    if (!ex) return;
    cancelInFlight();
    const next: Record<string, string> = {};
    for (const key of CONTINUOUS_KEYS) {
      next[key] = String(ex.input[key]);
    }
    next.Wilderness_Area = String(ex.input.Wilderness_Area);
    next.Soil_Type = String(ex.input.Soil_Type);
    setValues(next);
    setSoilSearch('');
    setFormError(null);
    setPredictError(null);
    setResult(null);
    setActiveLocalRecord(null);
  };

  const applyInputValues = (input: ClassificationPredictRequest) => {
    const next: Record<string, string> = {};
    for (const key of CONTINUOUS_KEYS) {
      next[key] = String(input[key]);
    }
    next.Wilderness_Area = String(input.Wilderness_Area);
    next.Soil_Type = String(input.Soil_Type);
    setValues(next);
    setSoilSearch('');
    setFormError(null);
    setPredictError(null);
    setResult(null);
  };

  useEffect(() => {
    if (!initialized && examples.length > 0) {
      applyExample(0);
      setInitialized(true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [examples, initialized]);

  const soilChoices = useMemo(() => {
    const raw = schemaQuery.data?.input_schema.user_facing?.soil_type?.choices ?? {};
    return Object.entries(raw)
      .map(([id, name]) => ({ id: Number(id), name }))
      .sort((a, b) => a.id - b.id);
  }, [schemaQuery.data]);

  const filteredSoils = useMemo(() => {
    const q = soilSearch.trim().toLowerCase();
    if (!q) return soilChoices;
    return soilChoices.filter(
      (opt) => String(opt.id).includes(q) || opt.name.toLowerCase().includes(q),
    );
  }, [soilChoices, soilSearch]);

  const wildernessChoices = useMemo(() => {
    const raw = schemaQuery.data?.input_schema.user_facing?.wilderness_area?.choices ?? {};
    return Object.entries(raw)
      .map(([id, name]) => ({ id: Number(id), name }))
      .sort((a, b) => a.id - b.id);
  }, [schemaQuery.data]);

  const featureSpecMap = useMemo(() => {
    const userFacing = schemaQuery.data?.input_schema.user_facing?.continuous_features;
    const ranges = schemaQuery.data?.input_schema.continuous_feature_ranges ?? {};
    const map = new Map<string, ContinuousFeatureSpec>();
    if (userFacing && userFacing.length > 0) {
      for (const spec of userFacing) map.set(spec.name, spec);
    }
    for (const name of CONTINUOUS_KEYS) {
      if (!map.has(name)) map.set(name, { name, range: ranges[name] });
    }
    return map;
  }, [schemaQuery.data]);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setFormError(null);
    setPredictError(null);

    const parsed: Record<string, number> = {};
    for (const key of CONTINUOUS_KEYS) {
      const raw = (values[key] ?? '').trim();
      if (raw === '') {
        setFormError(`${key.replace(/_/g, ' ')} is required.`);
        return;
      }
      const num = Number(raw);
      if (!Number.isFinite(num)) {
        setFormError(`${key.replace(/_/g, ' ')} must be a finite number.`);
        return;
      }
      parsed[key] = num;
    }

    const wildernessId = Number(values.Wilderness_Area);
    if (!Number.isInteger(wildernessId) || wildernessId < 1 || wildernessId > 4) {
      setFormError('Wilderness Area must be an integer between 1 and 4.');
      return;
    }
    const soilId = Number(values.Soil_Type);
    if (!Number.isInteger(soilId) || soilId < 1 || soilId > 40) {
      setFormError('Soil Type must be an integer between 1 and 40.');
      return;
    }

    const payload: ClassificationPredictRequest = {
      Elevation: parsed.Elevation,
      Aspect: parsed.Aspect,
      Slope: parsed.Slope,
      Horizontal_Distance_To_Hydrology: parsed.Horizontal_Distance_To_Hydrology,
      Vertical_Distance_To_Hydrology: parsed.Vertical_Distance_To_Hydrology,
      Horizontal_Distance_To_Roadways: parsed.Horizontal_Distance_To_Roadways,
      Hillshade_9am: parsed.Hillshade_9am,
      Hillshade_Noon: parsed.Hillshade_Noon,
      Hillshade_3pm: parsed.Hillshade_3pm,
      Horizontal_Distance_To_Fire_Points: parsed.Horizontal_Distance_To_Fire_Points,
      Wilderness_Area: wildernessId,
      Soil_Type: soilId,
    };

    cancelInFlight();
    const requestId = requestSeqRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setPredicting(true);
    try {
      const response = await apiClient.predictClassification(payload, controller.signal);
      if (requestId !== requestSeqRef.current) return;
      setResult(response);
      recordPrediction({
        project: 'classification',
        route: '/forest-cover',
        title: activeLocalRecord
          ? 'Forest Cover Classification (Local Dataset)'
          : 'Forest Cover Classification',
        headline: response.predicted_label,
        detail: `Class ${response.predicted_class_id ?? '—'} · ${response.validation.wilderness_area_name}`,
        modelName: response.model_name,
        elapsedMs: response.elapsed_ms,
        exportData: {
          predicted_label: response.predicted_label,
          predicted_class_id: response.predicted_class_id,
          wilderness_area: response.validation.wilderness_area_name,
          soil_type: response.validation.soil_type_name,
          model_name: response.model_name,
          elapsed_ms: response.elapsed_ms,
          probabilities: response.probabilities,
          ...(activeLocalRecord
            ? {
                data_source: activeLocalRecord.dataset_name,
                record_id: activeLocalRecord.record_id,
                split: activeLocalRecord.split,
                ground_truth_class_id: activeLocalRecord.ground_truth.class_id,
                ground_truth_label: activeLocalRecord.ground_truth.label,
                evaluation_correct:
                  response.predicted_class_id === activeLocalRecord.ground_truth.class_id,
              }
            : {}),
        },
      });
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
    return <LoadingState message="Loading terrain classification schema and presets..." />;
  }

  if (schemaQuery.error || examplesQuery.error) {
    return (
      <ErrorState
        title="Unable to load forest intelligence workspace"
        error={(schemaQuery.error || examplesQuery.error)!}
        onRetry={() => {
          schemaQuery.reload();
          examplesQuery.reload();
        }}
      />
    );
  }

  const probabilityData = result?.probabilities
    ? Object.entries(result.probabilities)
        .map(([label, prob]) => ({ label, probability: prob }))
        .sort((a, b) => b.probability - a.probability)
    : [];

  const exportPayload: Record<string, unknown> | null = result
    ? {
        predicted_label: result.predicted_label,
        predicted_class_id: result.predicted_class_id,
        wilderness_area: result.validation.wilderness_area_name,
        soil_type: result.validation.soil_type_name,
        encoded_features: result.validation.encoded_feature_count,
        model_name: result.model_name,
        elapsed_ms: result.elapsed_ms,
        probabilities: result.probabilities,
      }
    : null;

  return (
    <PageTransition>
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone="info">Tabular Classifier</StatusBadge>
          <StatusBadge tone="neutral">7 cover types · 54 encoded features</StatusBadge>
        </div>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          Forest Intelligence
        </h1>
        <p className="text-sm text-ink-secondary max-w-2xl">
          Classify forest cover type from terrain, hydrology, solar hillshade, wilderness, and soil
          measurements.{' '}
          <button
            type="button"
            onClick={() => openMethodology('forest')}
            className="text-accent hover:underline font-medium"
          >
            Scope &amp; methodology
          </button>
        </p>
      </div>

      <div className="space-y-4">
        <ForestCoverLocalDatasetBar
          activeRecord={activeLocalRecord}
          onLoadRecord={(rec) => {
            cancelInFlight();
            setActiveLocalRecord(rec);
            applyInputValues(rec.input);
          }}
          onImportInput={(inp) => {
            cancelInFlight();
            setActiveLocalRecord(null);
            applyInputValues(inp);
          }}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3 xl:items-start">
        <form onSubmit={handleSubmit} className="xl:col-span-2 eco-card p-5 space-y-5" noValidate>
          {examples.length > 0 && (
            <div className="flex flex-wrap items-center gap-2 border-b border-borderline pb-4">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted mr-1">
                Presets
              </span>
              {examples.map((ex, idx) => (
                <button
                  key={ex.example_id}
                  type="button"
                  onClick={() => applyExample(idx)}
                  className="rounded-lg border border-border-strong bg-elevated px-3 py-1.5 text-xs font-medium text-ink transition-colors hover:border-accent hover:bg-primary-soft hover:text-accent"
                >
                  Example {idx + 1} · {ex.input.Elevation} m
                </button>
              ))}
            </div>
          )}

          {FEATURE_GROUPS.map((group) => (
            <div
              key={group.title}
              className="rounded-xl border border-borderline bg-subtle p-4 space-y-3"
            >
              <h2 className="text-xs font-semibold uppercase tracking-wide text-ink-secondary">
                {group.title}
              </h2>
              <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
                {group.keys.map((key) => {
                  const spec = featureSpecMap.get(key) ?? { name: key };
                  const rangeText =
                    Array.isArray(spec.range) && spec.range.length === 2
                      ? `Observed: ${spec.range[0]} – ${spec.range[1]}`
                      : null;
                  return (
                    <div key={spec.name}>
                      <label
                        htmlFor={`clf-${spec.name}`}
                        className="block text-xs font-medium text-ink-secondary mb-1"
                      >
                        {spec.name.replace(/_/g, ' ')}
                        {spec.unit && <span className="text-ink-muted"> ({spec.unit})</span>}
                      </label>
                      <input
                        id={`clf-${spec.name}`}
                        type="number"
                        step="any"
                        className="eco-input tabular-nums"
                        value={values[spec.name] ?? ''}
                        onChange={(e) => {
                          setActiveLocalRecord(null);
                          setValues((prev) => ({ ...prev, [spec.name]: e.target.value }));
                        }}
                        aria-describedby={rangeText ? `range-${spec.name}` : undefined}
                      />
                      {rangeText && (
                        <p
                          id={`range-${spec.name}`}
                          className="mt-1 text-[11px] text-ink-muted tabular-nums"
                        >
                          {rangeText}
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          ))}

          <div className="rounded-xl border border-borderline bg-subtle p-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="clf-wilderness" className="eco-label">
                Wilderness Area (4 choices)
              </label>
              <select
                id="clf-wilderness"
                className="eco-input"
                value={values.Wilderness_Area}
                onChange={(e) => {
                  setActiveLocalRecord(null);
                  setValues((prev) => ({ ...prev, Wilderness_Area: e.target.value }));
                }}
              >
                {wildernessChoices.map((choice) => (
                  <option key={choice.id} value={String(choice.id)}>
                    {choice.id} — {choice.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-2">
              <label htmlFor="clf-soil-search" className="eco-label mb-0">
                Soil Type (40 choices · searchable)
              </label>
                <div className="relative">
                  <Search
                    className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-ink-muted"
                    aria-hidden="true"
                  />
                  <input
                    id="clf-soil-search"
                    type="search"
                    placeholder="Filter by ID or description..."
                    className="eco-input pl-9 text-xs"
                    value={soilSearch}
                    onChange={(e) => setSoilSearch(e.target.value)}
                  />
                </div>
              <label htmlFor="clf-soil" className="sr-only">
                Select soil type
              </label>
              <select
                id="clf-soil"
                className="eco-input text-xs"
                value={values.Soil_Type}
                onChange={(e) => {
                  setActiveLocalRecord(null);
                  setValues((prev) => ({ ...prev, Soil_Type: e.target.value }));
                }}
              >
                {filteredSoils.length === 0 ? (
                  <option value={values.Soil_Type}>
                    No matches for filter (current ID: {values.Soil_Type})
                  </option>
                ) : (
                  filteredSoils.map((choice) => (
                    <option key={choice.id} value={String(choice.id)}>
                      {choice.id} — {choice.name}
                    </option>
                  ))
                )}
              </select>
                  <p className="text-[11px] font-medium text-ink-secondary">
                    Showing {filteredSoils.length} of {soilChoices.length} soil types.
                  </p>
            </div>
          </div>

          {formError && <ErrorState title="Input error" error={formError} />}

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <button type="submit" disabled={predicting} className="eco-btn-primary">
              <Play className="h-4 w-4" aria-hidden="true" />
              {predicting ? 'Classifying...' : 'Predict Forest Cover'}
            </button>
            <button
              type="button"
              onClick={() => {
                cancelInFlight();
                setValues(createEmptyValues());
                setSoilSearch('');
                setFormError(null);
                setPredictError(null);
                setResult(null);
              }}
              className="eco-btn-secondary"
            >
              <RotateCcw className="h-4 w-4" aria-hidden="true" />
              Reset
            </button>
          </div>
        </form>

        {/* Right: Classification Result */}
        <aside className="space-y-4">
          <div className="eco-card p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-ink">Classification Result</h2>
              {result && <StatusBadge tone="success">Completed</StatusBadge>}
            </div>

            {predictError && <ErrorState title="Classification failed" error={predictError} />}

            {predicting && (
              <div role="status" aria-live="polite" className="rounded-xl border border-borderline bg-subtle p-6 space-y-3">
                <div className="h-3 w-28 mx-auto rounded eco-skeleton" />
                <div className="h-8 w-40 mx-auto rounded eco-skeleton" />
                <div className="h-24 w-full rounded eco-skeleton" />
              </div>
            )}

            {!predicting && !result && !predictError && (
              <div className="rounded-xl border border-dashed border-border-strong bg-subtle px-4 py-12 text-center text-xs text-ink-muted leading-relaxed">
                <TreePine className="mx-auto mb-2.5 h-6 w-6 text-ink-muted" aria-hidden="true" />
                Adjust geographic measurements or select a preset, then click{' '}
                <strong className="text-ink">Predict Forest Cover</strong>.
              </div>
            )}

            <AnimatePresence mode="wait">
              {!predicting && result && (
                <motion.div
                  key={`${result.predicted_label}-${result.elapsed_ms}`}
                  initial={{ opacity: 0, y: 10, scale: 0.98 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
                  className="space-y-4"
                >
                  <div className="rounded-xl border border-primary/35 bg-primary-soft p-5 text-center">
                    <div className="text-[11px] font-semibold uppercase tracking-widest text-accent">
                      Predicted Cover Type
                    </div>
                    <div
                      data-testid="forest-predicted-label"
                      className="mt-1.5 text-2xl font-semibold text-ink tracking-tight"
                    >
                      {result.predicted_label}
                    </div>
                    <div className="mt-1.5 text-xs text-ink-secondary tabular-nums">
                      Class ID <strong className="text-ink">{result.predicted_class_id ?? 'Unavailable'}</strong>
                    </div>
                  </div>

                  {probabilityData.length > 0 ? (
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <h3 className="font-semibold uppercase tracking-wide text-ink-secondary">
                          Probability Distribution
                        </h3>
                        <span className="text-[11px] text-ink-muted whitespace-nowrap">Uncalibrated</span>
                      </div>
                      <div className="space-y-2.5 rounded-xl border border-borderline bg-subtle p-3.5">
                        {probabilityData.map((entry, idx) => {
                          const isTop = entry.label === result.predicted_label;
                          const pct = Math.min(100, Math.max(0, entry.probability * 100));
                          return (
                            <div key={entry.label} className="space-y-1 text-xs">
                              <div className="flex items-center justify-between gap-2">
                                <span
                                  className={`truncate ${
                                    isTop ? 'font-semibold text-accent' : 'text-ink-secondary'
                                  }`}
                                  title={entry.label}
                                >
                                  {entry.label}
                                </span>
                                <span className="font-mono text-[11px] tabular-nums text-ink shrink-0">
                                  {formatPercent(entry.probability, 2)}
                                </span>
                              </div>
                              <div className="h-2 w-full rounded-full bg-elevated overflow-hidden">
                                <motion.div
                                  initial={{ width: 0 }}
                                  animate={{ width: `${pct}%` }}
                                  transition={{
                                    duration: 0.45,
                                    delay: idx * 0.03,
                                    ease: [0.22, 1, 0.36, 1],
                                  }}
                                  className={`h-full rounded-full ${
                                    isTop ? 'bg-primary' : 'bg-olive'
                                  }`}
                                />
                              </div>
                            </div>
                          );
                        })}
                        <div className="flex flex-wrap items-center gap-3 pt-2 border-t border-borderline text-[11px] text-ink-muted">
                          <span className="inline-flex items-center gap-1.5">
                            <span className="inline-block h-2 w-2 rounded-sm bg-primary" aria-hidden="true" />
                            Predicted class
                          </span>
                          <span className="inline-flex items-center gap-1.5">
                            <span className="inline-block h-2 w-2 rounded-sm bg-olive" aria-hidden="true" />
                            Other classes
                          </span>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="rounded-xl border border-borderline bg-subtle p-3 text-xs text-ink-muted">
                      Per-class probabilities are unavailable for this model.
                    </div>
                  )}

                  <dl className="space-y-1.5 text-xs border-t border-borderline pt-3">
                    <div className="flex justify-between gap-2">
                      <dt className="text-ink-muted">Model</dt>
                      <dd className="font-medium text-ink">{result.model_name}</dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-ink-muted">Wilderness</dt>
                      <dd className="text-ink text-right">{result.validation.wilderness_area_name}</dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-ink-muted">Soil Type</dt>
                      <dd
                        className="text-ink text-right max-w-[190px] truncate"
                        title={result.validation.soil_type_name}
                      >
                        {result.validation.soil_type_id} · {result.validation.soil_type_name}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-ink-muted inline-flex items-center gap-1">
                        <Clock className="h-3 w-3" aria-hidden="true" /> Duration
                      </dt>
                      <dd className="font-mono text-ink tabular-nums">
                        {formatDurationMs(result.elapsed_ms)}
                      </dd>
                    </div>
                  </dl>

                  {exportPayload && (
                    <ExportResultBar
                      filenameBase={`ecovision-forest-${result.predicted_label.toLowerCase().replace(/\s+/g, '-')}`}
                      data={
                        activeLocalRecord
                          ? {
                              ...exportPayload,
                              data_source: activeLocalRecord.dataset_name,
                              record_id: activeLocalRecord.record_id,
                              split: activeLocalRecord.split,
                              ground_truth_class_id: activeLocalRecord.ground_truth.class_id,
                              ground_truth_label: activeLocalRecord.ground_truth.label,
                              evaluation_correct:
                                result.predicted_class_id === activeLocalRecord.ground_truth.class_id,
                            }
                          : exportPayload
                      }
                    />
                  )}

                  <DatasetComparisonCard
                    task="classification"
                    sourceLabel={
                      activeLocalRecord
                        ? activeLocalRecord.dataset_name
                        : 'Manual / Reference Input'
                    }
                    recordId={
                      activeLocalRecord ? `row-${activeLocalRecord.record_id}` : 'custom-input'
                    }
                    split={activeLocalRecord ? activeLocalRecord.split : 'unknown'}
                    splitNote={
                      activeLocalRecord
                        ? activeLocalRecord.split_note
                        : 'Manual, preset, or imported inputs have no verified ground truth unless loaded from the local Covertype dataset.'
                    }
                    actualLabel={
                      activeLocalRecord
                        ? `${activeLocalRecord.ground_truth.class_id}: ${activeLocalRecord.ground_truth.label}`
                        : null
                    }
                    predictionLabel={`${result.predicted_class_id ?? '—'}: ${result.predicted_label}`}
                    confidence={
                      result.probabilities
                        ? result.probabilities[result.predicted_label] ?? null
                        : null
                    }
                    isCorrect={
                      activeLocalRecord
                        ? result.predicted_class_id === activeLocalRecord.ground_truth.class_id
                        : null
                    }
                    elapsedMs={result.elapsed_ms}
                    hasGroundTruth={Boolean(activeLocalRecord)}
                    isCustomInput={!activeLocalRecord}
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
