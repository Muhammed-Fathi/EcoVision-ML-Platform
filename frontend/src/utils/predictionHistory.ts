import type { ProjectId } from '../types/api';

export const HISTORY_STORAGE_KEY = 'ecovision-prediction-history-v1';
const MAX_ENTRIES = 20;

export interface PredictionHistoryEntry {
  id: string;
  project: ProjectId;
  route: string;
  title: string;
  headline: string;
  detail: string;
  modelName: string;
  elapsedMs: number;
  createdAtIso: string;
  exportData: Record<string, unknown>;
}

const HISTORY_EVENT = 'ecovision:history-updated';

function emitUpdate() {
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent(HISTORY_EVENT));
  }
}

export function loadPredictionHistory(): PredictionHistoryEntry[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is PredictionHistoryEntry =>
        Boolean(item) &&
        typeof item === 'object' &&
        typeof (item as PredictionHistoryEntry).id === 'string' &&
        typeof (item as PredictionHistoryEntry).headline === 'string',
    );
  } catch {
    return [];
  }
}

export function recordPrediction(
  entry: Omit<PredictionHistoryEntry, 'id' | 'createdAtIso'>,
): PredictionHistoryEntry[] {
  const created: PredictionHistoryEntry = {
    ...entry,
    id: `${entry.project}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    createdAtIso: new Date().toISOString(),
  };
  const next = [created, ...loadPredictionHistory()].slice(0, MAX_ENTRIES);
  try {
    window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage quota or private browsing errors.
  }
  emitUpdate();
  return next;
}

export function clearPredictionHistory(): void {
  try {
    window.localStorage.removeItem(HISTORY_STORAGE_KEY);
  } catch {
    // Ignore storage errors.
  }
  emitUpdate();
}

export function subscribePredictionHistory(callback: () => void): () => void {
  if (typeof window === 'undefined') return () => {};
  const handler = () => callback();
  window.addEventListener(HISTORY_EVENT, handler);
  window.addEventListener('storage', handler);
  return () => {
    window.removeEventListener(HISTORY_EVENT, handler);
    window.removeEventListener('storage', handler);
  };
}

function triggerDownload(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function exportPredictionJson(filenameBase: string, data: Record<string, unknown>) {
  triggerDownload(`${filenameBase}.json`, JSON.stringify(data, null, 2), 'application/json;charset=utf-8');
}

function escapeCsvCell(value: unknown): string {
  const raw =
    value === null || value === undefined
      ? ''
      : typeof value === 'object'
        ? JSON.stringify(value)
        : String(value);
  if (/[",\r\n]/.test(raw)) {
    return `"${raw.replace(/"/g, '""')}"`;
  }
  return raw;
}

export function exportPredictionCsv(filenameBase: string, data: Record<string, unknown>) {
  const headers = Object.keys(data);
  const row = headers.map((key) => escapeCsvCell(data[key])).join(',');
  const csv = `${headers.map(escapeCsvCell).join(',')}\r\n${row}\r\n`;
  triggerDownload(`${filenameBase}.csv`, csv, 'text/csv;charset=utf-8');
}
