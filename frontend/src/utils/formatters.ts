import type { RegressionHistoryItem } from '../types/api';

export function formatInteger(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Unavailable';
  return Math.round(value).toLocaleString('en-US');
}

export function formatNumber(value: number | null | undefined, decimals = 2): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Unavailable';
  return value.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function formatMetric(value: unknown, decimals = 4): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Unavailable';
  return value.toFixed(decimals);
}

export function formatPercent(value: unknown, decimals = 2): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Unavailable';
  return `${(value * 100).toFixed(decimals)}%`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes < 0) return 'Unavailable';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

export function formatDurationMs(ms: number | null | undefined): string {
  if (typeof ms !== 'number' || !Number.isFinite(ms)) return 'Unavailable';
  if (ms < 1000) return `${ms.toFixed(1)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

export function humanizeFigureName(filename: string): string {
  return filename
    .replace(/\.png$/i, '')
    .replace(/^(fig)?\d+[_-]?/i, '')
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .trim();
}

export interface ParsedHistoryResult {
  items: RegressionHistoryItem[];
  errors: string[];
}

function parseNullableFinite(
  raw: unknown,
  field: string,
  rowLabel: string,
  errors: string[],
  { allowEmptyString = true }: { allowEmptyString?: boolean } = {},
): number | null {
  if (raw === null) return null;
  if (raw === undefined) {
    errors.push(`${rowLabel}: "${field}" is missing. Use explicit null (JSON) or empty cell (CSV) for missing observations.`);
    return null;
  }
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (trimmed === '' && allowEmptyString) return null;
    if (trimmed.toLowerCase() === 'null') return null;
    if (trimmed === '') {
      errors.push(`${rowLabel}: "${field}" must be a finite number or explicit null.`);
      return null;
    }
    if (!/^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/.test(trimmed)) {
      errors.push(
        `${rowLabel}: "${field}" value "${trimmed}" is malformed (use a finite decimal number, empty CSV cell, or null).`,
      );
      return null;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) {
      errors.push(`${rowLabel}: "${field}" must be a finite number.`);
      return null;
    }
    return parsed;
  }
  if (typeof raw === 'boolean' || typeof raw !== 'number' || !Number.isFinite(raw)) {
    errors.push(`${rowLabel}: "${field}" must be a finite number or null.`);
    return null;
  }
  return raw;
}

/**
 * Strictly parses a timestamp as Beijing local time (UTC+8) when no timezone offset
 * is provided, rejecting invalid calendar dates such as 2015-02-30 12:00:00.
 */
export function parseBeijingHourToEpochMs(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;

  const localMatch = /^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})(?::(\d{2}))?$/.exec(trimmed);
  if (localMatch) {
    const year = Number(localMatch[1]);
    const month = Number(localMatch[2]);
    const day = Number(localMatch[3]);
    const hour = Number(localMatch[4]);
    const minute = Number(localMatch[5]);
    const second = Number(localMatch[6] ?? '0');
    if (
      month < 1 ||
      month > 12 ||
      day < 1 ||
      day > 31 ||
      hour > 23 ||
      minute > 59 ||
      second > 59
    ) {
      return null;
    }
    // Round-trip via Date.UTC to reject overflow dates like Feb 30 or Apr 31.
    const check = new Date(Date.UTC(year, month - 1, day, hour, minute, second));
    if (
      check.getUTCFullYear() !== year ||
      check.getUTCMonth() !== month - 1 ||
      check.getUTCDate() !== day ||
      check.getUTCHours() !== hour ||
      check.getUTCMinutes() !== minute ||
      check.getUTCSeconds() !== second
    ) {
      return null;
    }
    // Interpret wall-clock date/time as Beijing local time (UTC+8).
    return check.getTime() - 8 * 3_600_000;
  }

  // Full ISO-8601 timestamp with explicit timezone offset (Z or ±HH:MM).
  const tzMatch = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?(Z|[+-]\d{2}:\d{2})$/.exec(trimmed);
  if (!tzMatch) return null;
  const year = Number(tzMatch[1]);
  const month = Number(tzMatch[2]);
  const day = Number(tzMatch[3]);
  const hour = Number(tzMatch[4]);
  const minute = Number(tzMatch[5]);
  const second = Number(tzMatch[6] ?? '0');
  const check = new Date(Date.UTC(year, month - 1, day, hour, minute, second));
  if (
    check.getUTCFullYear() !== year ||
    check.getUTCMonth() !== month - 1 ||
    check.getUTCDate() !== day ||
    check.getUTCHours() !== hour ||
    check.getUTCMinutes() !== minute ||
    check.getUTCSeconds() !== second
  ) {
    return null;
  }
  const ms = Date.parse(trimmed);
  return Number.isFinite(ms) ? ms : null;
}

/**
 * Strictly parses user-supplied CSV or JSON 168-hour history without fabricating
 * or interpolating any missing hours or values.
 */
export function parseRegressionHistory(
  rawText: string,
  issuanceTimestamp?: string,
): ParsedHistoryResult {
  const trimmed = rawText.trim();
  if (!trimmed) {
    return { items: [], errors: ['History input is empty. Provide exactly 168 hourly rows (CSV or JSON).'] };
  }

  const errors: string[] = [];
  let items: RegressionHistoryItem[] = [];

  if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
    try {
      const parsed = JSON.parse(trimmed) as unknown;
      const list = Array.isArray(parsed)
        ? parsed
        : parsed && typeof parsed === 'object' && Array.isArray((parsed as { history?: unknown }).history)
          ? (parsed as { history: unknown[] }).history
          : null;
      if (!list) {
        return {
          items: [],
          errors: ['JSON must be an array of {timestamp, pm25, pm10} objects (or an object with a "history" array).'],
        };
      }
      items = list.map((row, idx) => {
        const label = `Row ${idx + 1}`;
        if (!row || typeof row !== 'object' || Array.isArray(row)) {
          errors.push(`${label}: expected object with timestamp, pm25, and pm10.`);
          return { timestamp: '', pm25: null, pm10: null };
        }
        const rec = row as Record<string, unknown>;
        const keys = Object.keys(rec);
        const missingKeys = ['timestamp', 'pm25', 'pm10'].filter((k) => !Object.prototype.hasOwnProperty.call(rec, k));
        if (missingKeys.length > 0) {
          errors.push(
            `${label}: missing required keys (${missingKeys.join(', ')}). Use explicit null for missing observations.`,
          );
        }
        const extraKeys = keys.filter((k) => !['timestamp', 'pm25', 'pm10'].includes(k));
        if (extraKeys.length > 0) {
          errors.push(
            `${label}: unexpected history fields (${extraKeys.join(', ')}). Only timestamp, pm25, and pm10 are allowed.`,
          );
        }
        const ts = typeof rec.timestamp === 'string' ? rec.timestamp.trim() : '';
        if (!ts) {
          errors.push(`${label}: "timestamp" must be a non-empty string.`);
        }
        return {
          timestamp: ts,
          pm25: Object.prototype.hasOwnProperty.call(rec, 'pm25')
            ? parseNullableFinite(rec.pm25, 'pm25', label, errors, { allowEmptyString: false })
            : null,
          pm10: Object.prototype.hasOwnProperty.call(rec, 'pm10')
            ? parseNullableFinite(rec.pm10, 'pm10', label, errors, { allowEmptyString: false })
            : null,
        };
      });
    } catch (e) {
      return {
        items: [],
        errors: [`Invalid JSON syntax: ${e instanceof Error ? e.message : String(e)}`],
      };
    }
  } else {
    const lines = trimmed.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    if (lines.length === 0) {
      return { items: [], errors: ['CSV input contains no rows.'] };
    }
    const header = lines[0].split(',').map((col) => col.trim().toLowerCase());
    const seenHeaders = new Set<string>();
    const dupHeaders = new Set<string>();
    for (const col of header) {
      if (seenHeaders.has(col)) dupHeaders.add(col);
      seenHeaders.add(col);
    }
    if (dupHeaders.size > 0) {
      return {
        items: [],
        errors: [`CSV contains duplicate header columns (${Array.from(dupHeaders).join(', ')}). Use exact columns: timestamp,pm25,pm10.`],
      };
    }
    const tsIdx = header.indexOf('timestamp');
    const pm25Idx = header.indexOf('pm25');
    const pm10Idx = header.indexOf('pm10');
    if (tsIdx === -1 || pm25Idx === -1 || pm10Idx === -1) {
      return {
        items: [],
        errors: ['CSV header must include exact columns: timestamp,pm25,pm10'],
      };
    }
    const extraCols = header.filter((c) => !['timestamp', 'pm25', 'pm10'].includes(c));
    if (extraCols.length > 0) {
      errors.push(`CSV contains unexpected columns (${extraCols.join(', ')}). Use only: timestamp,pm25,pm10.`);
    }
    const expectedCols = header.length;
    items = lines.slice(1).map((line, idx) => {
      const label = `CSV line ${idx + 2}`;
      const cols = line.split(',');
      if (cols.length !== expectedCols) {
        errors.push(
          `${label}: inconsistent column count (expected ${expectedCols}, got ${cols.length}).`,
        );
        return { timestamp: '', pm25: null, pm10: null };
      }
      const ts = (cols[tsIdx] ?? '').trim();
      if (!ts) {
        errors.push(`${label}: timestamp is empty.`);
      }
      return {
        timestamp: ts,
        pm25: parseNullableFinite(cols[pm25Idx], 'pm25', label, errors, { allowEmptyString: true }),
        pm10: parseNullableFinite(cols[pm10Idx], 'pm10', label, errors, { allowEmptyString: true }),
      };
    });
  }

  if (items.length !== 168) {
    errors.push(`Expected exactly 168 preceding hourly records, got ${items.length}. Missing hours are never fabricated or interpolated.`);
  }

  const issuanceMs = issuanceTimestamp ? parseBeijingHourToEpochMs(issuanceTimestamp) : null;
  if (issuanceTimestamp && issuanceMs === null) {
    errors.push(`Issuance timestamp "${issuanceTimestamp}" is not a valid Beijing local-time (UTC+8) date/time.`);
  }

  // Validate top-of-hour consecutive timestamps (strictly 1 hour apart).
  const seenHours = new Set<number>();
  let reportedDuplicate = false;
  let reportedOrder = false;
  let reportedGap = false;
  let reportedFuture = false;

  const epochs: Array<number | null> = items.map((item, idx) => {
    if (!item.timestamp) return null;
    const ms = parseBeijingHourToEpochMs(item.timestamp);
    if (ms === null) {
      errors.push(`Row ${idx + 1}: invalid or unparseable timestamp "${item.timestamp}" (expected YYYY-MM-DD HH:MM:SS Beijing UTC+8).`);
      return null;
    }
    if (ms % 3_600_000 !== 0) {
      errors.push(`Row ${idx + 1}: timestamp "${item.timestamp}" must land on the exact hour (MM:SS = 00:00).`);
    }
    if (issuanceMs !== null && ms >= issuanceMs && !reportedFuture) {
      reportedFuture = true;
      errors.push(
        `Row ${idx + 1}: future or non-preceding observation "${item.timestamp}" must be strictly earlier than issuance timestamp "${issuanceTimestamp}".`,
      );
    }
    if (seenHours.has(ms) && !reportedDuplicate) {
      reportedDuplicate = true;
      errors.push(`Row ${idx + 1}: duplicate hourly timestamp "${item.timestamp}".`);
    }
    seenHours.add(ms);
    return ms;
  });

  for (let i = 1; i < epochs.length; i += 1) {
    const prev = epochs[i - 1];
    const curr = epochs[i];
    if (prev === null || curr === null) continue;
    const diff = curr - prev;
    if (diff < 0 && !reportedOrder) {
      reportedOrder = true;
      errors.push(
        `Out-of-order timestamps between row ${i} ("${items[i - 1].timestamp}") and row ${i + 1} ("${items[i].timestamp}"). Rows must be oldest-first.`,
      );
    } else if (diff > 3_600_000 && !reportedGap) {
      reportedGap = true;
      errors.push(
        `Timestamp gap between row ${i} ("${items[i - 1].timestamp}") and row ${i + 1} ("${items[i].timestamp}"). Hours must be strictly consecutive with no missing hours.`,
      );
    }
  }

  if (issuanceMs !== null && epochs.length > 0 && epochs[epochs.length - 1] !== null) {
    const lastMs = epochs[epochs.length - 1]!;
    if (lastMs !== issuanceMs - 3_600_000) {
      errors.push(
        `Final history row ("${items[items.length - 1].timestamp}") must be exactly 1 hour before issuance timestamp ("${issuanceTimestamp}").`,
      );
    }
  }

  return { items, errors };
}
