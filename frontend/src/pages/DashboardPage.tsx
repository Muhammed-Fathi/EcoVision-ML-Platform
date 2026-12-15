import { motion } from 'framer-motion';
import {
  Activity,
  ArrowRight,
  BarChart3,
  Clock,
  Database,
  Layers,
  Leaf,
  Sparkles,
  Trash2,
  TreePine,
  Wind,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AnimatedNumber } from '../components/AnimatedNumber';
import { MetricCard } from '../components/MetricCard';
import { PageTransition } from '../components/PageTransition';
import { ErrorState, LoadingState, UnavailableValue } from '../components/StatePanels';
import { StatusBadge } from '../components/StatusBadge';
import { useToast } from '../contexts/ToastContext';
import { useAsyncData } from '../hooks/useAsyncData';
import { useChartTheme } from '../hooks/useChartTheme';
import { apiClient } from '../services/apiClient';
import type { ProjectId } from '../types/api';
import { formatDurationMs, formatInteger } from '../utils/formatters';
import {
  clearPredictionHistory,
  loadPredictionHistory,
  subscribePredictionHistory,
  type PredictionHistoryEntry,
} from '../utils/predictionHistory';

const ENGINE_META: Record<
  ProjectId,
  {
    path: string;
    displayTitle: string;
    cta: string;
    label: string;
    scopeTag: string;
    icon: typeof Wind;
  }
> = {
  regression: {
    path: '/air-quality',
    displayTitle: 'Air Quality Forecasting',
    cta: 'Open Air Quality',
    label: 'Historical Forecast',
    scopeTag: 'PM2.5 · t + 1h (UTC+8)',
    icon: Wind,
  },
  classification: {
    path: '/forest-cover',
    displayTitle: 'Forest Cover Classification',
    cta: 'Open Forest Intelligence',
    label: 'Tabular Classifier',
    scopeTag: '7 cover types · 54 features',
    icon: TreePine,
  },
  images: {
    path: '/plant-disease',
    displayTitle: 'Plant Disease Detection',
    cta: 'Open AI Plant Scanner',
    label: 'Lab Image Classifier',
    scopeTag: '38 leaf disease classes',
    icon: Leaf,
  },
};

const staggerContainer = {
  hidden: { opacity: 0 },
  show: {
    opacity: 1,
    transition: { staggerChildren: 0.055 },
  },
};

const staggerItem = {
  hidden: { opacity: 0, y: 10 },
  show: { opacity: 1, y: 0, transition: { duration: 0.26, ease: [0.22, 1, 0.36, 1] } },
};

export function DashboardPage() {
  const chartTheme = useChartTheme();
  const { pushToast } = useToast();

  const modelsQuery = useAsyncData((signal) => apiClient.getModels(signal), []);
  const datasetsQuery = useAsyncData((signal) => apiClient.getDatasets(signal), []);
  const readyQuery = useAsyncData((signal) => apiClient.getHealthReady(signal), []);
  const [history, setHistory] = useState<PredictionHistoryEntry[]>(loadPredictionHistory);

  useEffect(() => subscribePredictionHistory(() => setHistory(loadPredictionHistory())), []);

  const isLoading = modelsQuery.loading || datasetsQuery.loading;
  const loadError = modelsQuery.error || datasetsQuery.error;

  const reloadAll = () => {
    modelsQuery.reload();
    datasetsQuery.reload();
    readyQuery.reload();
  };

  if (isLoading) {
    return <LoadingState message="Loading live environmental intelligence metrics..." />;
  }

  if (loadError) {
    return (
      <ErrorState
        title="Backend reporting data unavailable"
        error={loadError}
        onRetry={reloadAll}
      />
    );
  }

  const modelsData = modelsQuery.data;
  const datasetsData = datasetsQuery.data;
  const readiness = readyQuery.data?.data ?? null;

  const allHaveRaw =
    Boolean(datasetsData && datasetsData.datasets.length > 0) &&
    datasetsData!.datasets.every(
      (d) => typeof d.record_count_before === 'number' && Number.isFinite(d.record_count_before),
    );
  const allHaveEligible =
    Boolean(datasetsData && datasetsData.datasets.length > 0) &&
    datasetsData!.datasets.every(
      (d) => typeof d.record_count_after === 'number' && Number.isFinite(d.record_count_after),
    );

  const totalRaw = allHaveRaw
    ? datasetsData!.datasets.reduce((acc, d) => acc + (d.record_count_before as number), 0)
    : null;
  const totalEligible = allHaveEligible
    ? datasetsData!.datasets.reduce((acc, d) => acc + (d.record_count_after as number), 0)
    : null;

  const datasetChartData = (datasetsData?.datasets ?? []).map((ds) => ({
    name:
      ds.project === 'regression'
        ? 'Air Quality'
        : ds.project === 'classification'
          ? 'Forest Cover'
          : 'PlantVillage',
    Raw: typeof ds.record_count_before === 'number' ? ds.record_count_before : null,
    Eligible: typeof ds.record_count_after === 'number' ? ds.record_count_after : null,
  }));

  const splitChartData = (datasetsData?.datasets ?? []).map((ds) => ({
    name:
      ds.project === 'regression'
        ? 'Air Quality'
        : ds.project === 'classification'
          ? 'Forest Cover'
          : 'PlantVillage',
    Train: typeof ds.train_count === 'number' ? ds.train_count : null,
    Validation: typeof ds.validation_count === 'number' ? ds.validation_count : null,
    Test: typeof ds.test_count === 'number' ? ds.test_count : null,
  }));

  const readyCount = readiness
    ? Object.values(readiness.projects).filter((p) => p.ready).length
    : null;

  const legendFormatter = (value: string) => (
    <span style={{ color: chartTheme.legendText, fontSize: '12px', fontWeight: 500 }}>{value}</span>
  );

  return (
    <PageTransition>
      {/* Executive Hero */}
      <section className="relative overflow-hidden rounded-2xl border border-border-strong eco-hero p-6 sm:p-8 lg:p-9 shadow-card">
        <div
          className="pointer-events-none absolute inset-0 eco-grid-texture opacity-75"
          aria-hidden="true"
        />
        <div
          className="pointer-events-none absolute -right-24 -top-24 h-64 w-64 rounded-full bg-primary/15 blur-3xl"
          aria-hidden="true"
        />
        <div className="relative z-10 flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
          <div className="min-w-0 max-w-2xl space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge tone="info">
                <Sparkles className="h-3 w-3 shrink-0" aria-hidden="true" />
                Environmental AI Workspace
              </StatusBadge>
              <StatusBadge tone={readiness?.ready ? 'success' : 'warning'}>
                {readiness ? `${readyCount}/3 engines ready` : 'Readiness unavailable'}
              </StatusBadge>
            </div>
            <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-ink leading-[1.12]">
              Environmental Intelligence
            </h1>
            <p className="text-base sm:text-lg text-ink-secondary font-normal leading-relaxed">
              Discover patterns. Predict outcomes. Explore your environment.
            </p>
            <p className="text-sm text-ink-muted">
              Three intelligent systems. One unified workspace.
            </p>
          </div>

          <div className="flex min-w-0 flex-wrap items-center gap-2.5 shrink-0">
            <Link to="/plant-disease" className="eco-btn-primary">
              <Leaf className="h-4 w-4 shrink-0" aria-hidden="true" />
              Launch Plant Scanner
            </Link>
            <Link to="/performance" className="eco-btn-secondary">
              <BarChart3 className="h-4 w-4 shrink-0" aria-hidden="true" />
              Model Analytics
            </Link>
            <Link
              to="/datasets"
              className="eco-btn-ghost border border-border-strong/70 bg-surface/65"
            >
              <Database className="h-4 w-4 shrink-0" aria-hidden="true" />
              Data Explorer
            </Link>
          </div>
        </div>
      </section>

      {/* Animated KPI Strip */}
      <motion.section
        aria-label="Platform summary metrics"
        variants={staggerContainer}
        initial="hidden"
        animate="show"
        className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4 items-stretch"
      >
        <motion.div variants={staggerItem} className="h-full">
          <div className="h-full [&>*]:h-full">
            <MetricCard
              label="AI Engines"
              value={
                modelsData ? <AnimatedNumber value={modelsData.total_projects} /> : 'Unavailable'
              }
              subtitle="Air quality · Forest cover · Leaf imagery"
              icon={<Layers className="h-4 w-4" />}
              accent="primary"
            />
          </div>
        </motion.div>
        <motion.div variants={staggerItem} className="h-full">
          <div className="h-full [&>*]:h-full">
            <MetricCard
              label="Evaluated Model Families"
              value={
                modelsData ? (
                  <AnimatedNumber value={modelsData.total_evaluated_model_families} />
                ) : (
                  'Unavailable'
                )
              }
              subtitle="Benchmarked with baselines kept separate"
              icon={<BarChart3 className="h-4 w-4" />}
              accent="gold"
            />
          </div>
        </motion.div>
        <motion.div variants={staggerItem} className="h-full">
          <div className="h-full [&>*]:h-full">
            <MetricCard
              label="Eligible Records"
              value={
                totalEligible !== null ? <AnimatedNumber value={totalEligible} /> : 'Unavailable'
              }
              subtitle={
                totalRaw !== null
                  ? `From ${formatInteger(totalRaw)} total raw records`
                  : 'Dataset counts unavailable'
              }
              icon={<Database className="h-4 w-4" />}
              accent="neutral"
            />
          </div>
        </motion.div>
        <motion.div variants={staggerItem} className="h-full">
          <div className="h-full [&>*]:h-full">
            <MetricCard
              label="System Readiness"
              value={readiness ? (readiness.ready ? 'Operational' : 'Degraded') : 'Unavailable'}
              subtitle={
                readiness
                  ? `${readyCount}/3 models ready · max concurrency ${readiness.max_concurrent_inferences}`
                  : 'Backend readiness check unavailable'
              }
              icon={<Activity className="h-4 w-4" />}
              accent={readiness?.ready ? 'primary' : 'warning'}
            />
          </div>
        </motion.div>
      </motion.section>

      {/* Three Intelligence Engine Cards */}
      <section aria-label="Intelligence engines" className="space-y-3">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold tracking-tight text-ink">Intelligence Engines</h2>
            <p className="text-xs text-ink-muted">
              Held-out test metrics reported strictly by task type.
            </p>
          </div>
        </div>

        <motion.div
          variants={staggerContainer}
          initial="hidden"
          animate="show"
          className="grid grid-cols-1 gap-4 lg:grid-cols-3 items-stretch"
        >
          {(modelsData?.models ?? []).map((model) => {
            const meta = ENGINE_META[model.project];
            const Icon = meta.icon;
            const testMetrics = model.headline_test_metrics ?? {};
            const isRegression = model.project === 'regression';
            const ds = datasetsData?.datasets.find((d) => d.project === model.project);
            const rawCount =
              typeof ds?.record_count_before === 'number' ? ds.record_count_before : null;
            const eligibleCount =
              typeof ds?.record_count_after === 'number' ? ds.record_count_after : null;
            const retentionPct =
              rawCount && eligibleCount ? Math.min(100, (eligibleCount / rawCount) * 100) : null;

            return (
              <motion.article
                key={model.project}
                variants={staggerItem}
                className="eco-card-hover p-5 flex h-full flex-col justify-between gap-5"
              >
                <div className="space-y-4">
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex items-start gap-3 min-w-0 flex-1">
                      <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-primary/30 bg-primary-soft text-accent">
                        <Icon className="h-5 w-5" aria-hidden="true" />
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="text-[11px] font-semibold uppercase tracking-wide text-accent">
                          {meta.label}
                        </div>
                        <h3 className="mt-0.5 text-[15px] font-semibold leading-snug text-ink">
                          {meta.displayTitle}
                        </h3>
                      </div>
                    </div>
                    <StatusBadge tone={model.ready ? 'success' : 'warning'}>
                      {model.ready ? 'Ready' : model.artifact_status}
                    </StatusBadge>
                  </div>

                  <div className="rounded-xl border border-borderline bg-subtle px-3.5 py-2.5 text-xs space-y-1">
                    <div className="flex items-center justify-between gap-2 text-ink-muted">
                      <span>Selected Model</span>
                      <span className="whitespace-nowrap tabular-nums">
                        {model.evaluated_model_families} families
                      </span>
                    </div>
                    <div className="font-semibold text-ink leading-snug break-words">
                      {model.model_name}
                    </div>
                    <p
                      className="text-[11px] text-ink-muted leading-snug"
                      title={model.title}
                    >
                      {model.title}
                    </p>
                  </div>

                  {isRegression ? (
                    <div className="grid grid-cols-2 gap-3 text-xs">
                      <div className="rounded-xl border border-borderline bg-elevated/60 p-3">
                        <div className="text-ink-secondary">Test R²</div>
                        <div className="mt-1 text-xl font-semibold text-accent tabular-nums">
                          {typeof testMetrics.R2 === 'number' ? (
                            <AnimatedNumber value={testMetrics.R2} decimals={4} />
                          ) : (
                            <UnavailableValue />
                          )}
                        </div>
                      </div>
                      <div className="rounded-xl border border-borderline bg-elevated/60 p-3">
                        <div className="text-ink-secondary">Test RMSE (µg/m³)</div>
                        <div className="mt-1 text-xl font-semibold text-ink tabular-nums">
                          {typeof testMetrics.RMSE === 'number' ? (
                            <AnimatedNumber value={testMetrics.RMSE} decimals={2} />
                          ) : (
                            <UnavailableValue />
                          )}
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="grid grid-cols-2 gap-3 text-xs">
                      <div className="rounded-xl border border-borderline bg-elevated/60 p-3">
                        <div className="text-ink-secondary">Test Accuracy</div>
                        <div className="mt-1 text-xl font-semibold text-accent tabular-nums">
                          {typeof testMetrics.accuracy === 'number' ? (
                            <AnimatedNumber
                              value={testMetrics.accuracy * 100}
                              decimals={2}
                              suffix="%"
                            />
                          ) : (
                            <UnavailableValue />
                          )}
                        </div>
                      </div>
                      <div className="rounded-xl border border-borderline bg-elevated/60 p-3">
                        <div className="text-ink-secondary">Test Macro F1</div>
                        <div className="mt-1 text-xl font-semibold text-ink tabular-nums">
                          {typeof testMetrics.macro_f1 === 'number' ? (
                            <AnimatedNumber value={testMetrics.macro_f1} decimals={4} />
                          ) : (
                            <UnavailableValue />
                          )}
                        </div>
                      </div>
                    </div>
                  )}

                  {ds && (
                    <div className="space-y-1.5 pt-1">
                      <div className="flex items-center justify-between gap-2 text-[11px] text-ink-muted">
                        <span>{meta.scopeTag}</span>
                        <span className="tabular-nums text-ink-secondary whitespace-nowrap">
                          {formatInteger(eligibleCount)} / {formatInteger(rawCount)}
                        </span>
                      </div>
                      {retentionPct !== null && (
                        <div className="h-1.5 w-full rounded-full bg-elevated overflow-hidden">
                          <div
                            className="h-full rounded-full bg-primary transition-all duration-700"
                            style={{ width: `${retentionPct}%` }}
                          />
                        </div>
                      )}
                    </div>
                  )}
                </div>

                <Link
                  to={meta.path}
                  className="inline-flex items-center justify-between rounded-xl border border-border-strong bg-elevated px-3.5 py-2.5 text-xs font-semibold text-ink transition-all duration-150 hover:border-primary hover:bg-primary hover:text-primary-ink"
                >
                  <span>{meta.cta}</span>
                  <ArrowRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                </Link>
              </motion.article>
            );
          })}
        </motion.div>
      </section>

      {/* Theme-aware charts */}
      <section className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <div className="eco-card p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">Dataset Scale (Raw vs. Eligible)</h2>
              <p className="text-xs text-ink-muted">Record counts after quality filtering</p>
            </div>
            <Link to="/datasets" className="text-xs font-medium text-accent hover:underline whitespace-nowrap">
              Details
            </Link>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={datasetChartData} margin={{ top: 8, right: 12, left: 4, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fontSize: 11, fill: chartTheme.axis }}
                  axisLine={{ stroke: chartTheme.grid }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: chartTheme.axis }}
                  tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                  axisLine={false}
                  tickLine={false}
                  domain={[0, 'auto']}
                />
                <Tooltip
                  cursor={{ fill: chartTheme.cursorFill }}
                  contentStyle={chartTheme.tooltipStyle}
                  labelStyle={chartTheme.tooltipLabelStyle}
                  itemStyle={chartTheme.tooltipItemStyle}
                  formatter={(value: number) => [value.toLocaleString('en-US'), '']}
                />
                <Legend formatter={legendFormatter} wrapperStyle={{ paddingTop: '8px' }} />
                <Bar dataKey="Raw" fill={chartTheme.series4} radius={[6, 6, 0, 0]} />
                <Bar dataKey="Eligible" fill={chartTheme.series1} radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="eco-card p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">Train / Validation / Test Splits</h2>
              <p className="text-xs text-ink-muted">Strict holdout partition allocation</p>
            </div>
            <Link to="/performance" className="text-xs font-medium text-accent hover:underline whitespace-nowrap">
              Compare
            </Link>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={splitChartData} margin={{ top: 8, right: 12, left: 4, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fontSize: 11, fill: chartTheme.axis }}
                  axisLine={{ stroke: chartTheme.grid }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: chartTheme.axis }}
                  tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                  axisLine={false}
                  tickLine={false}
                  domain={[0, 'auto']}
                />
                <Tooltip
                  cursor={{ fill: chartTheme.cursorFill }}
                  contentStyle={chartTheme.tooltipStyle}
                  labelStyle={chartTheme.tooltipLabelStyle}
                  itemStyle={chartTheme.tooltipItemStyle}
                  formatter={(value: number) => [value.toLocaleString('en-US'), '']}
                />
                <Legend formatter={legendFormatter} wrapperStyle={{ paddingTop: '8px' }} />
                <Bar dataKey="Train" stackId="a" fill={chartTheme.series2} />
                <Bar dataKey="Validation" stackId="a" fill={chartTheme.series1} />
                <Bar dataKey="Test" stackId="a" fill={chartTheme.series3} radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Local browser prediction history */}
      <section aria-label="Local prediction history" className="eco-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-ink inline-flex items-center gap-2">
              <Clock className="h-4 w-4 text-accent shrink-0" aria-hidden="true" />
              Recent Local Predictions
            </h2>
            <p className="text-xs text-ink-muted">
              Browser-only history of your completed runs (uploaded images are never stored).
            </p>
          </div>
          {history.length > 0 && (
            <button
              type="button"
              onClick={() => {
                clearPredictionHistory();
                pushToast('Cleared local prediction history', 'info');
              }}
              className="eco-btn-ghost py-1.5 px-2.5 text-xs border border-borderline text-danger hover:text-danger"
            >
              <Trash2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              Clear history
            </button>
          )}
        </div>

        {history.length === 0 ? (
          <div className="rounded-xl border border-dashed border-border-strong bg-subtle px-4 py-6 text-center text-xs text-ink-muted">
            No completed predictions yet. Run a forecast, cover-type classification, or leaf scan to populate local history.
          </div>
        ) : (
          <div className="divide-y divide-borderline rounded-xl border border-borderline bg-subtle overflow-hidden">
            {history.slice(0, 6).map((item) => (
              <Link
                key={item.id}
                to={item.route}
                className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-xs transition-colors hover:bg-elevated"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-semibold text-ink">{item.title}</span>
                    <StatusBadge tone="neutral" wrap>
                      {item.modelName}
                    </StatusBadge>
                  </div>
                  <div className="mt-1 text-ink-secondary break-words">{item.detail}</div>
                </div>
                <div className="text-right shrink-0">
                  <div className="font-semibold text-accent tabular-nums">{item.headline}</div>
                  <div className="text-[11px] text-ink-muted tabular-nums">
                    {formatDurationMs(item.elapsedMs)}
                  </div>
                </div>
              </Link>
            ))}
          </div>
        )}
      </section>
    </PageTransition>
  );
}
