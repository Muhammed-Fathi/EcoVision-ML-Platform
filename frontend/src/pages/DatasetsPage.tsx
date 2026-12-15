import { ChevronDown, ChevronUp, Database, ExternalLink, Leaf, TreePine, Wind } from 'lucide-react';
import { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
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
import { formatInteger } from '../utils/formatters';

const DATASET_TABS: Array<{ id: ProjectId; label: string; subtitle: string; icon: typeof Wind }> = [
  { id: 'regression', label: 'Beijing Air Quality', subtitle: 'Hourly environmental readings', icon: Wind },
  { id: 'classification', label: 'UCI Covertype', subtitle: 'Forest terrain & soil records', icon: TreePine },
  { id: 'images', label: 'PlantVillage', subtitle: 'Labeled leaf imagery', icon: Leaf },
];

function summarizeObject(obj: Record<string, unknown> | undefined | null): string {
  if (!obj || typeof obj !== 'object') return 'Unavailable';
  const entries = Object.entries(obj);
  if (entries.length === 0) return 'None reported';
  return entries
    .slice(0, 6)
    .map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v) : String(v)}`)
    .join(' · ');
}

function formatQualityField(value: Record<string, unknown> | number | null | undefined): string {
  if (value === null || value === undefined) return 'Unavailable';
  if (typeof value === 'number') {
    return Number.isFinite(value) ? formatInteger(value) : 'Unavailable';
  }
  return summarizeObject(value);
}

// Central CP05-R1 fix preserved: safely format structured attribution objects & scalar notes.
function formatReportValue(value: unknown): string {
  if (value === null || value === undefined) return 'Unavailable';
  if (typeof value === 'string') return value || 'Unavailable';
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  return JSON.stringify(value) ?? 'Unavailable';
}

function renderStep(step: string | Record<string, unknown>): string {
  if (typeof step === 'string') return step;
  const label = step.step ?? step.name ?? step.action ?? 'step';
  const detail = step.decision ?? step.description ?? step.summary ?? '';
  return detail ? `${String(label)} — ${String(detail)}` : JSON.stringify(step);
}

export function DatasetsPage() {
  const chartTheme = useChartTheme();
  const { openMethodology } = useWorkspace();
  const [activeTab, setActiveTab] = useState<ProjectId>('regression');
  const [showAttribution, setShowAttribution] = useState(false);

  const detailQuery = useAsyncData((signal) => apiClient.getDatasetDetail(activeTab, signal), [activeTab]);
  const qualityQuery = useAsyncData((signal) => apiClient.getDatasetQuality(activeTab, signal), [activeTab]);
  const splitsQuery = useAsyncData((signal) => apiClient.getDatasetSplits(activeTab, signal), [activeTab]);

  const loading = detailQuery.loading || qualityQuery.loading || splitsQuery.loading;
  const error = detailQuery.error || qualityQuery.error || splitsQuery.error;

  const reloadAll = () => {
    detailQuery.reload();
    qualityQuery.reload();
    splitsQuery.reload();
  };

  const detail = detailQuery.data;
  const quality = qualityQuery.data;
  const splits = splitsQuery.data;

  const attributionEntries = Object.entries(detail?.attribution ?? {});
  // Central CP05-R1 fix preserved: normalize scalar string or array notes safely.
  const qualityNotes = Array.isArray(quality?.notes)
    ? quality.notes
    : quality?.notes === null || quality?.notes === undefined || quality.notes === ''
      ? []
      : [quality.notes];

  const splitChartData = splits
    ? [
        { name: 'Train', count: splits.train_count ?? 0, color: chartTheme.series2 },
        { name: 'Validation', count: splits.validation_count ?? 0, color: chartTheme.series1 },
        { name: 'Test', count: splits.test_count ?? 0, color: chartTheme.series3 },
      ]
    : [];

  return (
    <PageTransition>
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone="info">Data Catalog</StatusBadge>
          <StatusBadge tone="neutral">Quality · Splits · EDA</StatusBadge>
        </div>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          Data Explorer
        </h1>
        <p className="text-sm text-ink-secondary max-w-2xl">
          Inspect dataset scale, partitioning strategy, quality summaries, preprocessing workflows,
          and published exploratory figures.{' '}
          <button
            type="button"
            onClick={() => openMethodology(activeTab === 'regression' ? 'air' : activeTab === 'classification' ? 'forest' : 'plant')}
            className="text-accent hover:underline font-medium"
          >
            Scope &amp; attribution
          </button>
        </p>
      </div>

      {/* Dataset selector cards */}
      <div role="tablist" aria-label="Dataset tabs" className="grid grid-cols-1 gap-3 md:grid-cols-3">
        {DATASET_TABS.map(({ id, label, subtitle, icon: Icon }) => {
          const active = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveTab(id)}
              className={`flex items-center gap-3.5 rounded-card border p-4 text-left transition-all duration-150 ${
                active
                  ? 'border-primary bg-primary-soft shadow-card'
                  : 'border-borderline bg-surface hover:border-border-strong hover:bg-elevated/60'
              }`}
            >
              <div
                className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border ${
                  active
                    ? 'border-primary/40 bg-primary text-primary-ink'
                    : 'border-borderline bg-elevated text-ink-secondary'
                }`}
              >
                <Icon className="h-5 w-5" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <div className={`text-sm font-semibold truncate ${active ? 'text-accent' : 'text-ink'}`}>
                  {label}
                </div>
                <div className="text-xs text-ink-muted truncate">{subtitle}</div>
              </div>
            </button>
          );
        })}
      </div>

      {loading && <LoadingState message="Loading dataset catalog metadata and figures..." />}
      {error && !loading && (
        <ErrorState title="Unable to load dataset reports" error={error} onRetry={reloadAll} />
      )}

      {!loading && !error && detail && quality && splits && (
        <div className="space-y-6">
          {/* Summary header & KPI strip */}
          <section className="eco-card p-5 space-y-5">
            <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
              <div className="space-y-1.5 min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <StatusBadge tone="neutral">{detail.phase}</StatusBadge>
                  {detail.license && (
                    <StatusBadge tone="success" wrap>
                      {detail.license}
                    </StatusBadge>
                  )}
                </div>
                <h2 className="text-xl font-semibold text-ink inline-flex items-center gap-2">
                  <Database className="h-5 w-5 text-accent shrink-0" aria-hidden="true" />
                  <span className="break-words">{detail.dataset_name}</span>
                </h2>
              </div>
              {detail.source_url && (
                <a
                  href={detail.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="eco-btn-secondary text-xs py-2 px-3 shrink-0"
                >
                  Official Source
                  <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                </a>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5 text-xs pt-2 border-t border-borderline">
              <div className="rounded-xl bg-subtle border border-borderline p-3.5">
                <div className="text-ink-muted">Raw Records</div>
                <div className="text-lg font-semibold text-ink tabular-nums mt-0.5">
                  {formatInteger(quality.record_count_before)}
                </div>
              </div>
              <div className="rounded-xl bg-subtle border border-borderline p-3.5">
                <div className="text-ink-muted">Eligible Records</div>
                <div className="text-lg font-semibold text-accent tabular-nums mt-0.5">
                  {formatInteger(quality.record_count_after)}
                </div>
              </div>
              <div className="rounded-xl bg-subtle border border-borderline p-3.5">
                <div className="text-ink-muted">Train Split</div>
                <div className="text-lg font-semibold text-ink tabular-nums mt-0.5">
                  {formatInteger(splits.train_count)}
                </div>
              </div>
              <div className="rounded-xl bg-subtle border border-borderline p-3.5">
                <div className="text-ink-muted">Validation Split</div>
                <div className="text-lg font-semibold text-ink tabular-nums mt-0.5">
                  {formatInteger(splits.validation_count)}
                </div>
              </div>
              <div className="rounded-xl bg-subtle border border-borderline p-3.5">
                <div className="text-ink-muted">Test Split</div>
                <div className="text-lg font-semibold text-gold tabular-nums mt-0.5">
                  {formatInteger(splits.test_count)}
                </div>
              </div>
            </div>
          </section>

          {/* Partition distribution + quality indicators */}
          <section className="grid grid-cols-1 gap-5 xl:grid-cols-2">
            <div className="eco-card p-5 space-y-4">
              <div>
                <h3 className="text-sm font-semibold text-ink">Partition Distribution</h3>
                <p className="mt-1 text-xs text-ink-muted leading-relaxed">
                  {splits.strategy ?? 'Unavailable'}
                </p>
              </div>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={splitChartData} margin={{ top: 8, right: 16, left: 4, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={chartTheme.grid} vertical={false} />
                    <XAxis
                      dataKey="name"
                      tick={{ fontSize: 12, fill: chartTheme.axis }}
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
                      formatter={(value: number) => [value.toLocaleString('en-US'), 'Records']}
                    />
                    <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                      {splitChartData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="eco-card p-5 space-y-4">
              <h3 className="text-sm font-semibold text-ink">Data Quality Indicators</h3>
              <dl className="space-y-3 text-xs">
                <div className="rounded-xl border border-borderline bg-subtle p-3.5">
                  <dt className="font-semibold text-ink">Missing Values (Before → After)</dt>
                  <dd className="mt-1.5 text-ink-secondary break-words space-y-1">
                    <div>Before: {formatQualityField(quality.missing_values_before)}</div>
                    <div>After: {formatQualityField(quality.missing_values_after)}</div>
                  </dd>
                </div>
                <div className="rounded-xl border border-borderline bg-subtle p-3.5">
                  <dt className="font-semibold text-ink">Duplicate Handling (Before → After)</dt>
                  <dd className="mt-1.5 text-ink-secondary tabular-nums break-words">
                    {formatQualityField(quality.duplicate_count_before)} →{' '}
                    {formatQualityField(quality.duplicate_count_after)}
                  </dd>
                </div>
                {splits.grouping_audit_summary && (
                  <div className="rounded-xl border border-gold/35 bg-gold-soft p-3.5 text-ink">
                    <div className="font-semibold text-gold">Grouping Audit Summary</div>
                    <p className="mt-1 text-ink-secondary break-words">
                      {summarizeObject(splits.grouping_audit_summary)}
                    </p>
                  </div>
                )}
              </dl>
            </div>
          </section>

          {/* Visual Preprocessing Workflow */}
          {quality.steps.length > 0 && (
            <section className="eco-card p-5 space-y-4">
              <h3 className="text-sm font-semibold text-ink">
                Preprocessing Pipeline ({quality.steps.length} stages)
              </h3>
              <ol className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {quality.steps.map((step, i) => (
                  <li
                    key={i}
                    className="flex items-start gap-3 rounded-xl border border-borderline bg-subtle p-3.5 text-xs text-ink-secondary"
                  >
                    <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg border border-primary/35 bg-primary-soft font-mono text-[11px] font-semibold text-accent">
                      {i + 1}
                    </span>
                    <span className="leading-relaxed break-words">{renderStep(step)}</span>
                  </li>
                ))}
              </ol>
            </section>
          )}

          {/* Published EDA Figure Gallery */}
          <section className="space-y-3">
            <h3 className="text-sm font-semibold text-ink">
              Exploratory &amp; Evaluation Gallery ({detail.figures.length})
            </h3>
            <FigureViewer figures={detail.figures} />
          </section>

          {/* Secondary Source Attribution, License & Notes (collapsible to keep workspace calm) */}
          {(attributionEntries.length > 0 || qualityNotes.length > 0) && (
            <section className="eco-card overflow-hidden">
              <button
                type="button"
                onClick={() => setShowAttribution((prev) => !prev)}
                aria-expanded={showAttribution}
                className="flex w-full items-center justify-between px-5 py-3.5 text-left hover:bg-elevated/60 transition-colors"
              >
                <div>
                  <h3 className="text-sm font-semibold text-ink">
                    Source Attribution, License &amp; Quality Metadata
                  </h3>
                  <p className="text-xs text-ink-muted">
                    {detail.license ? `License: ${detail.license} · ` : ''}
                    {attributionEntries.length} attribution fields
                    {qualityNotes.length > 0 ? ` · ${qualityNotes.length} notes` : ''}
                  </p>
                </div>
                {showAttribution ? (
                  <ChevronUp className="h-4 w-4 text-ink-muted shrink-0" aria-hidden="true" />
                ) : (
                  <ChevronDown className="h-4 w-4 text-ink-muted shrink-0" aria-hidden="true" />
                )}
              </button>
              {showAttribution && (
                <div className="border-t border-borderline p-5 space-y-4 text-xs">
                  {attributionEntries.length > 0 && (
                    <dl aria-label="Dataset attribution" className="grid grid-cols-1 gap-3 md:grid-cols-2">
                      {attributionEntries.map(([key, value]) => (
                        <div key={key} className="min-w-0 rounded-xl border border-borderline bg-subtle p-3">
                          <dt className="font-semibold text-ink capitalize">
                            {key.replace(/_/g, ' ')}
                          </dt>
                          <dd className="mt-1 text-ink-secondary break-words [overflow-wrap:anywhere]">
                            {formatReportValue(value)}
                          </dd>
                        </div>
                      ))}
                    </dl>
                  )}
                  {qualityNotes.length > 0 && (
                    <div className="rounded-xl border border-borderline bg-subtle p-3.5 space-y-1.5">
                      <div className="font-semibold text-ink">Dataset Notes</div>
                      <ul className="list-disc pl-4 space-y-1 text-ink-secondary">
                        {qualityNotes.map((note, idx) => (
                          <li key={idx} className="break-words">
                            {formatReportValue(note)}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}
            </section>
          )}
        </div>
      )}
    </PageTransition>
  );
}
