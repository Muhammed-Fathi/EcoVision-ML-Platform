import { describe, expect, it } from 'vitest';
import {
  formatBytes,
  formatDurationMs,
  formatInteger,
  formatMetric,
  formatPercent,
  humanizeFigureName,
  parseRegressionHistory,
} from '../src/utils/formatters';

function build168HoursCsv(startUtcPlus8 = '2015-05-25 12:00:00'): string {
  const startMs = Date.parse(`${startUtcPlus8.replace(' ', 'T')}+08:00`);
  const rows = ['timestamp,pm25,pm10'];
  for (let i = 0; i < 168; i += 1) {
    const dt = new Date(startMs + i * 3_600_000 + 8 * 3_600_000); // shift to format UTC fields as UTC+8
    const ts = `${dt.getUTCFullYear()}-${String(dt.getUTCMonth() + 1).padStart(2, '0')}-${String(dt.getUTCDate()).padStart(2, '0')} ${String(dt.getUTCHours()).padStart(2, '0')}:00:00`;
    rows.push(`${ts},${i === 5 ? '' : 50 + (i % 20)},${80 + (i % 30)}`);
  }
  return rows.join('\n');
}

describe('formatters', () => {
  it('formats metrics, percentages, counts, bytes, and durations safely', () => {
    expect(formatInteger(410000)).toBe('410,000');
    expect(formatInteger(null)).toBe('Unavailable');
    expect(formatMetric(0.95295315, 4)).toBe('0.9530');
    expect(formatMetric(NaN, 4)).toBe('Unavailable');
    expect(formatMetric(undefined, 4)).toBe('Unavailable');
    expect(formatPercent(0.9469, 2)).toBe('94.69%');
    expect(formatPercent(null, 2)).toBe('Unavailable');
    expect(formatBytes(0)).toBe('0 B');
    expect(formatBytes(2048)).toBe('2.0 KiB');
    expect(formatBytes(10 * 1024 * 1024)).toBe('10.00 MiB');
    expect(formatDurationMs(432.3)).toBe('432.3 ms');
    expect(formatDurationMs(1741.8)).toBe('1.74 s');
    expect(humanizeFigureName('fig11_confusion_matrix_test_winner.png')).toBe(
      'Confusion Matrix Test Winner',
    );
  });

  it('accepts valid 168-hour CSV with explicit missing PM2.5 preserved as null', () => {
    const csv = build168HoursCsv('2015-05-25 12:00:00');
    const parsed = parseRegressionHistory(csv, '2015-06-01 12:00:00');
    expect(parsed.errors).toEqual([]);
    expect(parsed.items).toHaveLength(168);
    expect(parsed.items[5].pm25).toBeNull();
    expect(parsed.items[0].timestamp).toBe('2015-05-25 12:00:00');
    expect(parsed.items[167].timestamp).toBe('2015-06-01 11:00:00');
  });

  it('accepts valid 168-hour JSON history array', () => {
    const startMs = Date.parse('2015-05-25T12:00:00+08:00');
    const list = Array.from({ length: 168 }, (_, i) => {
      const dt = new Date(startMs + i * 3_600_000 + 8 * 3_600_000);
      const ts = `${dt.getUTCFullYear()}-${String(dt.getUTCMonth() + 1).padStart(2, '0')}-${String(dt.getUTCDate()).padStart(2, '0')} ${String(dt.getUTCHours()).padStart(2, '0')}:00:00`;
      return { timestamp: ts, pm25: 40, pm10: 70 };
    });
    const parsed = parseRegressionHistory(JSON.stringify(list), '2015-06-01 12:00:00');
    expect(parsed.errors).toEqual([]);
    expect(parsed.items).toHaveLength(168);
  });

  it('rejects short history, timestamp gaps, extra columns, and issuance mismatch without fabricating', () => {
    const shortCsv = 'timestamp,pm25,pm10\n2015-06-01 10:00:00,10,20\n2015-06-01 11:00:00,12,24';
    const shortRes = parseRegressionHistory(shortCsv, '2015-06-01 12:00:00');
    expect(shortRes.errors.some((e) => e.includes('exactly 168'))).toBe(true);

    const extraCol = 'timestamp,pm25,pm10,so2\n2015-06-01 11:00:00,10,20,5';
    const extraRes = parseRegressionHistory(extraCol, '2015-06-01 12:00:00');
    expect(extraRes.errors.some((e) => e.includes('unexpected columns'))).toBe(true);

    const badJson = JSON.stringify([{ timestamp: '2015-06-01 11:00:00', pm25: 10, pm10: 20, rain: 0 }]);
    const badJsonRes = parseRegressionHistory(badJson, '2015-06-01 12:00:00');
    expect(badJsonRes.errors.some((e) => e.includes('unexpected history fields'))).toBe(true);

    const csvMismatch = build168HoursCsv('2015-05-25 12:00:00');
    const mismatchRes = parseRegressionHistory(csvMismatch, '2015-06-01 14:00:00');
    expect(mismatchRes.errors.some((e) => e.includes('1 hour before issuance'))).toBe(true);
  });

  it('rejects duplicate CSV headers, inconsistent columns, missing JSON keys, invalid dates, malformed strings, duplicates, out-of-order, gaps, and future hours', () => {
    const dupHeader = 'timestamp,pm25,pm10,pm25\n2015-06-01 11:00:00,10,20,10';
    expect(parseRegressionHistory(dupHeader).errors.some((e) => e.includes('duplicate header'))).toBe(true);

    const badColCount = 'timestamp,pm25,pm10\n2015-06-01 11:00:00,10';
    expect(parseRegressionHistory(badColCount).errors.some((e) => e.includes('inconsistent column count'))).toBe(true);

    const malformedCsv = 'timestamp,pm25,pm10\n2015-06-01 11:00:00,NaN,20';
    expect(parseRegressionHistory(malformedCsv).errors.some((e) => e.includes('malformed'))).toBe(true);

    const missingKeyJson = JSON.stringify([{ timestamp: '2015-06-01 11:00:00', pm25: 10 }]);
    expect(parseRegressionHistory(missingKeyJson).errors.some((e) => e.includes('missing required keys'))).toBe(true);

    const badDateCsv = 'timestamp,pm25,pm10\n2015-02-30 11:00:00,10,20';
    expect(parseRegressionHistory(badDateCsv).errors.some((e) => e.includes('invalid or unparseable'))).toBe(true);

    const dupHourCsv = [
      'timestamp,pm25,pm10',
      '2015-06-01 09:00:00,10,20',
      '2015-06-01 09:00:00,12,22',
    ].join('\n');
    expect(parseRegressionHistory(dupHourCsv).errors.some((e) => e.includes('duplicate hourly'))).toBe(true);

    const outOfOrderCsv = [
      'timestamp,pm25,pm10',
      '2015-06-01 10:00:00,10,20',
      '2015-06-01 09:00:00,12,22',
    ].join('\n');
    expect(parseRegressionHistory(outOfOrderCsv).errors.some((e) => e.includes('Out-of-order'))).toBe(true);

    const gapCsv = [
      'timestamp,pm25,pm10',
      '2015-06-01 08:00:00,10,20',
      '2015-06-01 10:00:00,12,22',
    ].join('\n');
    expect(parseRegressionHistory(gapCsv).errors.some((e) => e.includes('Timestamp gap'))).toBe(true);

    const futureCsv = 'timestamp,pm25,pm10\n2015-06-01 12:00:00,10,20';
    expect(
      parseRegressionHistory(futureCsv, '2015-06-01 12:00:00').errors.some((e) => e.includes('future or non-preceding')),
    ).toBe(true);
  });
});
