import { AnimatePresence, motion } from 'framer-motion';
import {
  ArrowUpDown,
  Award,
  CheckCircle2,
  Leaf,
  Maximize2,
  TreePine,
  Wind,
  X,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { FigureViewer } from '../components/FigureViewer';
import { PageTransition } from '../components/PageTransition';
import { ErrorState, LoadingState } from '../components/StatePanels';
import { StatusBadge } from '../components/StatusBadge';
import { useWorkspace } from '../contexts/WorkspaceContext';
import { useAsyncData } from '../hooks/useAsyncData';
import { useChartTheme } from '../hooks/useChartTheme';
import { apiClient } from '../services/apiClient';
import type { ProjectId } from '../types/api';
import { formatMetric, formatPercent } from '../utils/formatters';

const TABS: Array<{ id: ProjectId; label: string; badge: string; icon: typeof Wind }> = [
  { id: 'regression', label: 'Air Quality', badge: '6 models', icon: Wind },
  { id: 'classification', label: 'Forest Cover', badge: '6 models', icon: TreePine },
  { id: 'images', label: 'Plant Disease', badge: '3 models', icon: Leaf },
];

type RegressionMetricKey = 'RMSE' | 'MAE' | 'MSE' | 'R2';
type ClassificationMetricKey =
  | 'accuracy'
  | 'balanced_accuracy'
  | 'macro_precision'
  | 'macro_recall'
  | 'macro_f1'
  | 'weighted_f1';

const METRIC_DEFINITIONS: Record<string, string> = {
  RMSE: 'Root Mean Squared Error (µg/m³). Penalizes larger PM2.5 errors; lower is better.',
  MAE: 'Mean Absolute Error (µg/m³). Average absolute forecast error; lower is better.',
  MSE: 'Mean Squared Error (µg/m³)²; lower is better.',
  R2: 'Coefficient of determination explaining PM2.5 variance; closer to 1.0 is better.',
  accuracy: 'Share of all samples classified correctly on the split.',
  balanced_accuracy: 'Mean recall across all classes, weighting rare classes equally.',
  macro_precision: 'Unweighted mean precision across classes.',
  macro_recall: 'Unweighted mean recall across classes.',
  macro_f1: 'Unweighted mean F1 across classes; balances precision and recall.',
  weighted_f1: 'Support-weighted mean F1 across classes.',
};

function getNumeric(row: Record<string, unknown>, ...keys: string[]): number | null {
  for (const key of keys) {
    const val = row[key];
    if (typeof val === 'number' && Number.isFinite(val)) return val;
  }
  return null;
}

function getModelLabel(row: Record<string, unknown>): string {
  const title = row.model_title;
  if (typeof title === 'string' && title.trim()) return title;
  const name = row.model_name;
  if (typeof name === 'string' && name.trim()) return name;
  const fam = row.model_family;
  if (typeof fam === 'string' && fam.trim()) return fam;
  return 'Unnamed model';
}

function shortenTickLabel(value: string): string {
  return value.length > 22 ? `${value.slice(0, 20)}…` : value;
}

export function PerformancePage() {
  const chartTheme = useChartTheme();
  const { openMethodology } = useWorkspace();

  const [activeTab, setActiveTab] = useState<ProjectId>('regression');
  const [regMetric, setRegMetric] = useState<RegressionMetricKey>('RMSE');
  const [clfMetric, setClfMetric] = useState<ClassificationMetricKey>('macro_f1');
  const [focusedAxis, setFocusedAxis] = useState(false);
  const [sortCol, setSortCol] = useState<string>('default');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');
  const [chartFullscreen, setChartFullscreen] = useState(false);

  const comparisonQuery = useAsyncData((signal) => apiClient.getModelComparison(activeTab, signal), [activeTab]);
  const metricsQuery = useAsyncData((signal) => apiClient.getModelMetrics(activeTab, signal), [activeTab]);
  const detailQuery = useAsyncData((signal) => apiClient.getModelDetail(activeTab, signal), [activeTab]);

  useEffect(() => {
    setSortCol('default');
    setFocusedAxis(false);
  }, [activeTab]);

  useEffect(() => {
    if (!chartFullscreen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setChartFullscreen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [chartFullscreen]);

  const loading = comparisonQuery.loading || metricsQuery.loading || detailQuery.loading;
  const error = comparisonQuery.error || metricsQuery.error || detailQuery.error;

  const reloadAll = () => {
    comparisonQuery.reload();
    metricsQuery.reload();
    detailQuery.reload();
  };

  const comparison = comparisonQuery.data;
  const metrics = metricsQuery.data;
  const detail = detailQuery.data;

  const isRegression = activeTab === 'regression';
  const rows = useMemo(() => comparison?.models ?? [], [comparison]);
  const baselines = comparison?.reference_baselines ?? [];
  const activeMetricKey = isRegression ? regMetric : clfMetric;
  const canUseFocusedAxis = isRegression && regMetric !== 'R2';

  const sortedRows = useMemo(() => {
    if (sortCol === 'default') return rows;
    const copy = [...rows];
    copy.sort((a, b) => {
      if (sortCol === 'name') {
        const cmp = getModelLabel(a).localeCompare(getModelLabel(b));
        return sortDir === 'asc' ? cmp : -cmp;
      }
      const va = getNumeric(a, sortCol, sortCol.replace(/^val_/, 'validation_'));
      const vb = getNumeric(b, sortCol, sortCol.replace(/^val_/, 'validation_'));
      if (va === null && vb === null) return 0;
      if (va === null) return 1;
      if (vb === null) return -1;
      return sortDir === 'asc' ? va - vb : vb - va;
    });
    return copy;
  }, [rows, sortCol, sortDir]);

  const toggleSort = (col: string, defaultDir: 'asc' | 'desc' = 'desc') => {
    if (sortCol === col) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortCol(col);
      setSortDir(defaultDir);
    }
  };

  const chartData = rows.map((row) => {
    const name = getModelLabel(row);
    const isBest = Boolean(row.is_best);
    if (isRegression) {
      return {
        name,
        isBest,
        Validation: getNumeric(row, `validation_${regMetric}`),
        Test: getNumeric(row, `test_${regMetric}`),
      };
    }
    return {
      name,
      isBest,
      Validation: getNumeric(row, `val_${clfMetric}`, `validation_${clfMetric}`),
      Test: getNumeric(row, `test_${clfMetric}`),
    };
  });

  const evalFigures = (detail?.figures ?? []).filter((f) => {
    const lower = f.filename.toLowerCase();
    return (
      lower.includes('compar') ||
      lower.includes('confusion') ||
      lower.includes('error') ||
      lower.includes('f1') ||
      lower.includes('runtime') ||
      lower.includes('recall') ||
      lower.includes('prediction')
    );
  });

  const legendFormatter = (value: string) => (
    <span style={{ color: chartTheme.legendText, fontSize: '12px', fontWeight: 500 }}>{value}</span>
  );

  const yDomain: [number | 'auto', number | 'auto'] = canUseFocusedAxis
    ? focusedAxis
      ? ['auto', 'auto']
      : [0, 'auto']
    : [0, 1];

  const renderChart = (heightClass: string) => (
    <div className="space-y-2.5">
      <div className={`${heightClass} w-full`}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} margin={{ top: 10, right: 16, left: 6, bottom: 32 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} vertical={false} />
            <XAxis
              dataKey="name"
              tick={{ fontSize: 11, fill: chartTheme.axis }}
              tickFormatter={shortenTickLabel}
              axisLine={{ stroke: chartTheme.grid }}
              tickLine={false}
              angle={-16}
              textAnchor="end"
              height={62}
              interval={0}
            />
            <YAxis
              tick={{ fontSize: 11, fill: chartTheme.axis }}
              axisLine={false}
              tickLine={false}
              domain={yDomain}
            />
            <Tooltip
              cursor={{ fill: chartTheme.cursorFill }}
              contentStyle={chartTheme.tooltipStyle}
              labelStyle={chartTheme.tooltipLabelStyle}
              itemStyle={chartTheme.tooltipItemStyle}
              formatter={(value: number, name: string, item) => {
                const isWinnerTest = name === 'Test' && Boolean((item?.payload as { isBest?: boolean })?.isBest);
                const formatted = typeof value === 'number' ? value.toFixed(4) : 'N/A';
                return [formatted, isWinnerTest ? 'Test (Selected Winner)' : name];
              }}
            />
            <Legend formatter={legendFormatter} wrapperStyle={{ paddingTop: '8px' }} />
            <Bar
              dataKey="Validation"
              fill={chartTheme.series3}
              radius={[6, 6, 0, 0]}
            />
            {/* Explicit fill prop ensures Recharts Legend swatch matches the green Test series (never #000). */}
            <Bar
              dataKey="Test"
              fill={chartTheme.series2}
              radius={[6, 6, 0, 0]}
            >
              {chartData.map((entry, idx) => (
                <Cell
                  key={idx}
                  fill={entry.isBest ? chartTheme.series1 : chartTheme.series2}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-ink-muted">
        <span className="inline-flex items-center gap-2">
          <span
            className="inline-block h-2.5 w-2.5 rounded-sm shrink-0"
            style={{ backgroundColor: chartTheme.series1 }}
            aria-hidden="true"
          />
          <span>Highlighted Test bar marks the validation-selected winner.</span>
        </span>
        {canUseFocusedAxis && (
          <span>
            {focusedAxis ? 'Axis truncated for narrow-range detail.' : 'Zero-based vertical axis.'}
          </span>
        )}
      </div>
    </div>
  );

  const renderSortHeader = (
    label: string,
    col: string,
    align: 'left' | 'right' = 'right',
    defaultDir: 'asc' | 'desc' = 'desc',
  ) => (
    <th
      className={`px-3 py-2.5 font-semibold whitespace-nowrap ${
        align === 'left' ? 'text-left' : 'text-right'
      }`}
    >
      <button
        type="button"
        onClick={() => toggleSort(col, defaultDir)}
        className={`inline-flex items-center gap-1 hover:text-accent transition-colors whitespace-nowrap ${
          sortCol === col ? 'text-accent' : ''
        }`}
      >
        <span>{label}</span>
        <ArrowUpDown className="h-3 w-3 opacity-70 shrink-0" aria-hidden="true" />
      </button>
    </th>
  );

  return (
    <PageTransition>
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone="info">15 Evaluated Model Families</StatusBadge>
          <StatusBadge tone="neutral">Baselines Reported Separately</StatusBadge>
        </div>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          Model Analytics
        </h1>
        <p className="text-sm text-ink-secondary max-w-2xl">
          Compare validation and held-out test metrics across every evaluated model family.{' '}
          <button
            type="button"
            onClick={() =>
              openMethodology(
                activeTab === 'regression'
                  ? 'air'
                  : activeTab === 'classification'
                    ? 'forest'
                    : 'plant',
              )
            }
            className="text-accent hover:underline font-medium"
          >
            Evaluation scope
          </button>
        </p>
      </div>

      {/* Project Tabs */}
      <div role="tablist" aria-label="Model project tabs" className="flex flex-wrap gap-2">
        {TABS.map(({ id, label, badge, icon: Icon }) => {
          const active = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveTab(id)}
              className={`inline-flex items-center gap-2 whitespace-nowrap rounded-xl border px-4 py-2.5 text-sm font-medium transition-all duration-150 ${
                active
                  ? 'border-primary bg-primary text-primary-ink shadow-card'
                  : 'border-borderline bg-surface text-ink-secondary hover:border-border-strong hover:text-ink'
              }`}
            >
              <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{label}</span>
              <span
                className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                  active ? 'bg-black/15 text-primary-ink' : 'bg-elevated text-ink-muted'
                }`}
              >
                {badge}
              </span>
            </button>
          );
        })}
      </div>

      {loading && <LoadingState message="Loading model comparison analytics..." />}
      {error && !loading && (
        <ErrorState title="Unable to load performance data" error={error} onRetry={reloadAll} />
      )}

      {!loading && !error && comparison && metrics && detail && (
        <div className="space-y-6">
          {/* Selected model highlight */}
          <section className="eco-card p-5 sm:p-6 flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
            <div className="space-y-1.5 min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <StatusBadge tone="gold">
                  <Award className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  Selected Winner
                </StatusBadge>
                <StatusBadge tone="neutral">
                  {comparison.evaluated_model_families}/{comparison.required_model_families} families
                </StatusBadge>
                {metrics.cross_check.matches_comparison_csv && (
                  <StatusBadge tone="success">
                    <CheckCircle2 className="h-3 w-3 shrink-0" aria-hidden="true" />
                    Verified
                  </StatusBadge>
                )}
              </div>
              <h2 className="text-xl font-semibold text-ink break-words">
                {comparison.selected_model}
              </h2>
              <p className="text-xs text-ink-muted">
                Selected by{' '}
                <strong className="text-ink-secondary">{comparison.selection_metric}</strong>
              </p>
            </div>

            {isRegression ? (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs shrink-0">
                {(['MAE', 'MSE', 'RMSE', 'R2'] as const).map((k) => (
                  <div
                    key={k}
                    title={METRIC_DEFINITIONS[k]}
                    className="rounded-xl border border-borderline bg-subtle px-3.5 py-2.5"
                  >
                    <div className="text-ink-muted whitespace-nowrap">Test {k}</div>
                    <div className="text-base font-semibold text-ink tabular-nums mt-0.5">
                      {formatMetric(metrics.test[k], k === 'MSE' ? 2 : 4)}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 text-xs shrink-0">
                <div
                  title={METRIC_DEFINITIONS.accuracy}
                  className="rounded-xl border border-borderline bg-subtle px-3.5 py-2.5"
                >
                  <div className="text-ink-muted whitespace-nowrap">Test Accuracy</div>
                  <div className="text-base font-semibold text-accent tabular-nums mt-0.5">
                    {formatPercent(metrics.test.accuracy, 2)}
                  </div>
                </div>
                <div
                  title={METRIC_DEFINITIONS.macro_f1}
                  className="rounded-xl border border-borderline bg-subtle px-3.5 py-2.5"
                >
                  <div className="text-ink-muted whitespace-nowrap">Test Macro F1</div>
                  <div className="text-base font-semibold text-ink tabular-nums mt-0.5">
                    {formatMetric(metrics.test.macro_f1, 4)}
                  </div>
                </div>
                <div
                  title={METRIC_DEFINITIONS.weighted_f1}
                  className="rounded-xl border border-borderline bg-subtle px-3.5 py-2.5"
                >
                  <div className="text-ink-muted whitespace-nowrap">Test Weighted F1</div>
                  <div className="text-base font-semibold text-ink tabular-nums mt-0.5">
                    {formatMetric(metrics.test.weighted_f1, 4)}
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* Interactive Comparison Chart + Fullscreen */}
          <section className="eco-card p-5 space-y-4">
            <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-sm font-semibold text-ink">
                    Validation vs. Held-Out Test Comparison
                  </h2>
                  {canUseFocusedAxis && focusedAxis && (
                    <StatusBadge tone="warning">Truncated axis</StatusBadge>
                  )}
                </div>
                <p className="text-xs text-ink-muted mt-0.5">
                  {METRIC_DEFINITIONS[activeMetricKey]}
                </p>
              </div>
              <div
                data-testid="metric-toolbar"
                className="flex flex-wrap items-center gap-2.5 shrink-0"
              >
                {isRegression ? (
                  <div className="flex items-center gap-2 shrink-0 max-w-full">
                    <label
                      htmlFor="reg-metric-select"
                      className="whitespace-nowrap shrink-0 text-xs font-semibold text-ink-secondary"
                    >
                      Metric
                    </label>
                    <select
                      id="reg-metric-select"
                      value={regMetric}
                      onChange={(e) => setRegMetric(e.target.value as RegressionMetricKey)}
                      className="eco-input w-auto min-w-[205px] max-w-full py-1.5 pr-8 text-xs shrink-0"
                    >
                      <option value="RMSE">RMSE (µg/m³ · lower better)</option>
                      <option value="MAE">MAE (µg/m³ · lower better)</option>
                      <option value="MSE">MSE (lower better)</option>
                      <option value="R2">R² (higher better)</option>
                    </select>
                  </div>
                ) : (
                  <div className="flex items-center gap-2 shrink-0 max-w-full">
                    <label
                      htmlFor="clf-metric-select"
                      className="whitespace-nowrap shrink-0 text-xs font-semibold text-ink-secondary"
                    >
                      Metric
                    </label>
                    <select
                      id="clf-metric-select"
                      value={clfMetric}
                      onChange={(e) => setClfMetric(e.target.value as ClassificationMetricKey)}
                      className="eco-input w-auto min-w-[185px] max-w-full py-1.5 pr-8 text-xs shrink-0"
                    >
                      <option value="accuracy">Accuracy</option>
                      <option value="balanced_accuracy">Balanced Accuracy</option>
                      <option value="macro_precision">Macro Precision</option>
                      <option value="macro_recall">Macro Recall</option>
                      <option value="macro_f1">Macro F1</option>
                      <option value="weighted_f1">Weighted F1</option>
                    </select>
                  </div>
                )}

                {canUseFocusedAxis && (
                  <button
                    type="button"
                    onClick={() => setFocusedAxis((prev) => !prev)}
                    className={`eco-btn-ghost h-[34px] px-2.5 py-0 text-xs border ${
                      focusedAxis
                        ? 'border-gold/50 bg-gold-soft text-gold'
                        : 'border-borderline bg-subtle text-ink-secondary'
                    }`}
                  >
                    {focusedAxis ? 'Zero-based axis' : 'Zoom range'}
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => setChartFullscreen(true)}
                  className="eco-btn-ghost h-[34px] w-[34px] p-0 border border-borderline bg-subtle shrink-0"
                  aria-label="Inspect comparison chart fullscreen"
                >
                  <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>

            {renderChart('h-80')}
          </section>

          {/* Sortable Leaderboard */}
          <section className="eco-card overflow-hidden">
            <div className="border-b border-borderline px-5 py-3.5 flex flex-wrap items-center justify-between gap-2 bg-subtle">
              <h2 className="text-sm font-semibold text-ink">
                Model Comparison Leaderboard ({rows.length})
              </h2>
              <span className="text-xs text-ink-muted">Click column headers to sort</span>
            </div>
            <div className="overflow-x-auto">
              {isRegression ? (
                <table className="min-w-full divide-y divide-borderline text-xs">
                  <thead className="bg-elevated/60 text-ink-secondary">
                    <tr>
                      {renderSortHeader('Model Family', 'name', 'left', 'asc')}
                      {renderSortHeader('Val MAE', 'validation_MAE', 'right', 'asc')}
                      {renderSortHeader('Val RMSE', 'validation_RMSE', 'right', 'asc')}
                      {renderSortHeader('Val R²', 'validation_R2', 'right', 'desc')}
                      {renderSortHeader('Test MAE', 'test_MAE', 'right', 'asc')}
                      {renderSortHeader('Test MSE', 'test_MSE', 'right', 'asc')}
                      {renderSortHeader('Test RMSE', 'test_RMSE', 'right', 'asc')}
                      {renderSortHeader('Test R²', 'test_R2', 'right', 'desc')}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderline bg-surface">
                    {sortedRows.map((row, i) => {
                      const isBest = Boolean(row.is_best);
                      return (
                        <tr
                          key={i}
                          className={
                            isBest
                              ? 'bg-primary-soft/60'
                              : 'hover:bg-elevated/40 transition-colors'
                          }
                        >
                          <td className="px-3 py-3 font-medium text-ink whitespace-nowrap">
                            <span className="inline-flex items-center gap-2">
                              {getModelLabel(row)}
                              {isBest && <StatusBadge tone="gold">Selected</StatusBadge>}
                            </span>
                          </td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink-secondary">{formatMetric(row.validation_MAE, 3)}</td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink-secondary">{formatMetric(row.validation_RMSE, 3)}</td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink-secondary">{formatMetric(row.validation_R2, 4)}</td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink">{formatMetric(row.test_MAE, 3)}</td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink-secondary">{formatMetric(row.test_MSE, 2)}</td>
                          <td className="px-3 py-3 text-right tabular-nums font-semibold text-accent">{formatMetric(row.test_RMSE, 3)}</td>
                          <td className="px-3 py-3 text-right tabular-nums font-semibold text-accent">{formatMetric(row.test_R2, 4)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              ) : (
                <table className="min-w-full divide-y divide-borderline text-xs">
                  <thead className="bg-elevated/60 text-ink-secondary">
                    <tr>
                      {renderSortHeader('Model Family', 'name', 'left', 'asc')}
                      {renderSortHeader('Val Acc', 'val_accuracy')}
                      {renderSortHeader('Val Macro F1', 'val_macro_f1')}
                      {renderSortHeader('Test Acc', 'test_accuracy')}
                      {renderSortHeader('Test Bal Acc', 'test_balanced_accuracy')}
                      {renderSortHeader('Test Macro P', 'test_macro_precision')}
                      {renderSortHeader('Test Macro R', 'test_macro_recall')}
                      {renderSortHeader('Test Macro F1', 'test_macro_f1')}
                      {renderSortHeader('Test Wgt F1', 'test_weighted_f1')}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderline bg-surface">
                    {sortedRows.map((row, i) => {
                      const isBest = Boolean(row.is_best);
                      return (
                        <tr
                          key={i}
                          className={
                            isBest
                              ? 'bg-primary-soft/60'
                              : 'hover:bg-elevated/40 transition-colors'
                          }
                        >
                          <td className="px-3 py-3 font-medium text-ink whitespace-nowrap">
                            <span className="inline-flex items-center gap-2">
                              {getModelLabel(row)}
                              {isBest && <StatusBadge tone="gold">Selected</StatusBadge>}
                            </span>
                          </td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink-secondary">
                            {formatPercent(getNumeric(row, 'val_accuracy', 'validation_accuracy'), 2)}
                          </td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink-secondary">
                            {formatMetric(getNumeric(row, 'val_macro_f1', 'validation_macro_f1'), 4)}
                          </td>
                          <td className="px-3 py-3 text-right tabular-nums font-semibold text-accent">
                            {formatPercent(row.test_accuracy, 2)}
                          </td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink-secondary">
                            {formatMetric(row.test_balanced_accuracy, 4)}
                          </td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink-secondary">
                            {formatMetric(row.test_macro_precision, 4)}
                          </td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink-secondary">
                            {formatMetric(row.test_macro_recall, 4)}
                          </td>
                          <td className="px-3 py-3 text-right tabular-nums font-semibold text-accent">
                            {formatMetric(row.test_macro_f1, 4)}
                          </td>
                          <td className="px-3 py-3 text-right tabular-nums text-ink-secondary">
                            {formatMetric(row.test_weighted_f1, 4)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </section>

          {/* Reference Baselines (Strictly Separated) */}
          {baselines.length > 0 && (
            <section className="eco-card p-5 space-y-3 border-l-4 border-l-gold">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-ink">
                  Reference Baselines (Separate from Model Count)
                </h2>
                <StatusBadge tone="gold">Reference Only</StatusBadge>
              </div>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-borderline text-xs">
                  <thead className="bg-subtle text-ink-muted">
                    <tr>
                      <th className="px-3 py-2 text-left font-semibold whitespace-nowrap">Baseline</th>
                      {isRegression ? (
                        <>
                          <th className="px-3 py-2 text-right font-semibold whitespace-nowrap">Matched n</th>
                          <th className="px-3 py-2 text-right font-semibold whitespace-nowrap">Test MAE</th>
                          <th className="px-3 py-2 text-right font-semibold whitespace-nowrap">Test RMSE</th>
                          <th className="px-3 py-2 text-right font-semibold whitespace-nowrap">Test R²</th>
                        </>
                      ) : (
                        <>
                          <th className="px-3 py-2 text-right font-semibold whitespace-nowrap">Test Accuracy</th>
                          <th className="px-3 py-2 text-right font-semibold whitespace-nowrap">Test Balanced Acc</th>
                          <th className="px-3 py-2 text-right font-semibold whitespace-nowrap">Test Macro F1</th>
                          <th className="px-3 py-2 text-right font-semibold whitespace-nowrap">Test Weighted F1</th>
                        </>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderline">
                    {baselines.map((b, idx) => (
                      <tr key={idx}>
                        <td className="px-3 py-2.5 font-medium text-ink whitespace-nowrap">
                          {getModelLabel(b)}
                        </td>
                        {isRegression ? (
                          <>
                            <td className="px-3 py-2.5 text-right tabular-nums text-ink-secondary">{String(b.n_matched_records ?? '—')}</td>
                            <td className="px-3 py-2.5 text-right tabular-nums text-ink-secondary">{formatMetric(b.test_MAE, 3)}</td>
                            <td className="px-3 py-2.5 text-right tabular-nums text-ink-secondary">{formatMetric(b.test_RMSE, 3)}</td>
                            <td className="px-3 py-2.5 text-right tabular-nums text-ink-secondary">{formatMetric(b.test_R2, 4)}</td>
                          </>
                        ) : (
                          <>
                            <td className="px-3 py-2.5 text-right tabular-nums text-ink-secondary">{formatPercent(b.test_accuracy, 2)}</td>
                            <td className="px-3 py-2.5 text-right tabular-nums text-ink-secondary">{formatMetric(b.test_balanced_accuracy, 4)}</td>
                            <td className="px-3 py-2.5 text-right tabular-nums text-ink-secondary">{formatMetric(b.test_macro_f1, 4)}</td>
                            <td className="px-3 py-2.5 text-right tabular-nums text-ink-secondary">{formatMetric(b.test_weighted_f1, 4)}</td>
                          </>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* Published Evaluation Figures & Confusion Matrices */}
          <section className="space-y-3">
            <h2 className="text-sm font-semibold text-ink">
              Evaluation Figures &amp; Confusion Matrices (
              {evalFigures.length > 0 ? evalFigures.length : detail.figures.length})
            </h2>
            <FigureViewer
              figures={evalFigures.length > 0 ? evalFigures : detail.figures}
              emptyMessage="No published evaluation figures available for this project."
            />
          </section>
        </div>
      )}

      {/* Fullscreen Chart Modal */}
      <AnimatePresence>
        {chartFullscreen && (
          <motion.div
            role="dialog"
            aria-modal="true"
            aria-label="Fullscreen comparison chart"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-[60] flex items-center justify-center p-4 backdrop-blur-sm"
            style={{ backgroundColor: 'var(--bg-overlay)' }}
            onClick={() => setChartFullscreen(false)}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.96 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.97 }}
              className="w-full max-w-5xl rounded-2xl border border-border-strong bg-surface p-5 shadow-elevated space-y-4"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between gap-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-sm font-semibold text-ink">
                      Validation vs. Test — {activeMetricKey}
                    </h3>
                    {canUseFocusedAxis && focusedAxis && (
                      <StatusBadge tone="warning">Truncated axis</StatusBadge>
                    )}
                  </div>
                  <p className="text-xs text-ink-muted">{METRIC_DEFINITIONS[activeMetricKey]}</p>
                </div>
                <button
                  type="button"
                  onClick={() => setChartFullscreen(false)}
                  className="rounded-lg p-1.5 text-ink-secondary hover:bg-elevated hover:text-ink"
                  aria-label="Close fullscreen chart"
                >
                  <X className="h-5 w-5" aria-hidden="true" />
                </button>
              </div>
              {renderChart('h-[65vh]')}
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </PageTransition>
  );
}
