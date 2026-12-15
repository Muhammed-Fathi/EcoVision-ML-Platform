/**
 * EcoVision A4-UX Real-Browser End-to-End Acceptance Suite.
 *
 * Targets the REAL single-port production FastAPI server (http://127.0.0.1:8000)
 * serving frontend/dist with NO mocked API responses.
 *
 * Windows CMD execution using built-in Microsoft Edge (no browser download):
 *   1. Terminal 1: scripts\run_web.bat
 *   2. Terminal 2: cd frontend && set PLAYWRIGHT_CHANNEL=msedge && npm run test:e2e
 *
 * Alternative using system Chrome:
 *   set PLAYWRIGHT_CHANNEL=chrome && npm run test:e2e
 */
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type Page } from '@playwright/test';

const CURRENT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(CURRENT_DIR, '..', '..');
const PARITY_PATH = path.join(REPO_ROOT, 'docs', 'evidence', 'A4', 'CP01', 'direct_inference_parity.json');
const SCREENSHOT_DIR = path.resolve(
  process.env.PLAYWRIGHT_SCREENSHOT_DIR || path.join(CURRENT_DIR, '..', 'test-results', 'screenshots'),
);

interface ParityManifest {
  regression: { station: string; timestamp: string; direct_prediction: number };
  classification: { direct_label: string; api_class_id: number };
  images_sample_1: {
    dataset_relative_path: string;
    sha256_verified_against_manifest: string;
    direct_class_name: string;
    direct_confidence: number;
  };
  images_sample_2: {
    dataset_relative_path: string;
    sha256_verified_against_manifest: string;
    direct_class_name: string;
    direct_confidence: number;
  };
}

const PARITY = JSON.parse(fs.readFileSync(PARITY_PATH, 'utf-8')) as ParityManifest;

const ROUTES: Array<{ path: string; heading: RegExp; darkShot: string; lightShot: string }> = [
  { path: '/', heading: /^Environmental Intelligence$/i, darkShot: 'dark_01_dashboard.png', lightShot: 'light_01_dashboard.png' },
  { path: '/air-quality', heading: /^Air Quality Intelligence$/i, darkShot: 'dark_02_air_quality.png', lightShot: 'light_02_air_quality.png' },
  { path: '/forest-cover', heading: /^Forest Intelligence$/i, darkShot: 'dark_03_forest_cover.png', lightShot: 'light_03_forest_cover.png' },
  { path: '/plant-disease', heading: /^AI Plant Scanner$/i, darkShot: 'dark_04_plant_disease.png', lightShot: 'light_04_plant_disease.png' },
  { path: '/performance', heading: /^Model Analytics$/i, darkShot: 'dark_05_performance.png', lightShot: 'light_05_performance.png' },
  { path: '/datasets', heading: /^Data Explorer$/i, darkShot: 'dark_06_datasets.png', lightShot: 'light_06_datasets.png' },
];

function resolveVerifiedSample(relativePath: string, expectedSha256: string): string {
  const candidates: string[] = [
    path.join(REPO_ROOT, 'data', 'plant_disease', 'plantvillage', 'raw', 'color'),
  ];
  if (process.env.ECOVISION_VERIFIED_IMAGE_SAMPLE_DIR) {
    candidates.push(path.resolve(process.env.ECOVISION_VERIFIED_IMAGE_SAMPLE_DIR));
  }
  candidates.push(path.join(REPO_ROOT, 'data', 'plant_disease', 'verified_samples'));

  for (const root of candidates) {
    const full = path.join(root, ...relativePath.split('/'));
    if (fs.existsSync(full) && fs.statSync(full).isFile()) {
      const digest = createHash('sha256').update(fs.readFileSync(full)).digest('hex');
      if (digest !== expectedSha256) {
        throw new Error(`SHA-256 mismatch for ${full}: expected ${expectedSha256}, got ${digest}`);
      }
      return full;
    }
  }
  throw new Error(
    `Verified sample missing (${relativePath}). Run: python scripts/fetch_verified_image_samples.py`,
  );
}

async function assertNoHorizontalOverflow(page: Page, label: string) {
  await expect
    .poll(async () => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), {
      message: `Horizontal overflow: ${label}`,
    })
    .toBeLessThanOrEqual(1);
}

function attachRuntimeMonitors(page: Page, allowExpected4xx = false) {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  const failedRequests: string[] = [];

  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('pageerror', (err) => {
    pageErrors.push(err.message);
  });
  page.on('response', (resp) => {
    if (resp.status() >= 400 && !(allowExpected4xx && resp.status() >= 400 && resp.status() < 500)) {
      failedRequests.push(`${resp.status()} ${resp.url()}`);
    }
  });

  return { consoleErrors, pageErrors, failedRequests };
}

test.describe('EcoVision A4-UX Single-Port Production E2E Qualification', () => {
  test.beforeAll(async ({ request }) => {
    fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
    for (const apiPath of [
      '/api/v1/health/live',
      '/api/v1/health/ready',
      '/api/v1/models',
      '/api/v1/datasets',
      '/docs',
      '/openapi.json',
    ]) {
      const resp = await request.get(apiPath);
      expect(resp.status(), apiPath).toBe(200);
    }

    const readyJson = await (await request.get('/api/v1/health/ready')).json();
    expect(readyJson.ready).toBe(true);

    for (const unknownPath of ['/api/v1/does-not-exist', '/api/unknown']) {
      const resp = await request.get(unknownPath);
      expect(resp.status(), unknownPath).toBe(404);
      expect(resp.headers()['content-type'] || '').toContain('application/json');
      const body = await resp.json();
      expect(body.error?.code).toBe('NOT_FOUND');
    }
  });

  test('dashboard metrics, 6 routes, dark/light themes, persistence, sidebar collapse, methodology & zero clutter', async ({ page }) => {
    const monitors = attachRuntimeMonitors(page);
    await page.setViewportSize({ width: 1440, height: 900 });

    await page.goto('/');
    await expect(page.getByRole('heading', { name: /^Environmental Intelligence$/i })).toBeVisible();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
    await expect(page.getByRole('region', { name: 'Platform summary metrics' }).getByText('15', { exact: true })).toBeVisible();
    await expect(page.getByText('Random Forest', { exact: true })).toBeVisible();
    await expect(page.getByText('HistGradientBoosting', { exact: true })).toBeVisible();
    await expect(page.getByText(/Platform Scientific Scope & Qualifications/i)).toHaveCount(0);

    // Methodology dialog preserves scientific documentation out of the main canvas
    await page.getByRole('button', { name: /Open methodology and scientific scope/i }).click();
    await expect(page.getByRole('dialog', { name: /Methodology and scientific scope/i })).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog', { name: /Methodology and scientific scope/i })).toBeHidden();

    // Dark-mode sweep across all 6 routes + direct refresh
    for (const route of ROUTES) {
      await page.goto(route.path);
      await expect(page.getByRole('heading', { name: route.heading })).toBeVisible();
      await page.reload();
      await expect(page.getByRole('heading', { name: route.heading })).toBeVisible();
      await assertNoHorizontalOverflow(page, `${route.path} dark 1440`);
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, route.darkShot), fullPage: true });
    }

    // Light theme toggle + persistence after reload + representative screenshots
    await page.goto('/');
    await page.getByTestId('theme-toggle').click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
    await page.reload();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
    for (const route of ROUTES) {
      await page.goto(route.path);
      await expect(page.getByRole('heading', { name: route.heading })).toBeVisible();
      await assertNoHorizontalOverflow(page, `${route.path} light 1440`);
      if (route.path === '/' || route.path === '/plant-disease' || route.path === '/performance') {
        await page.screenshot({ path: path.join(SCREENSHOT_DIR, route.lightShot), fullPage: true });
      }
    }

    // Switch back to default dark & verify desktop sidebar collapse persistence
    await page.goto('/');
    await page.getByTestId('theme-toggle').click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
    const sidebar = page.getByTestId('desktop-sidebar');
    await page.getByRole('button', { name: /Collapse sidebar/i }).click();
    await expect(sidebar).toHaveAttribute('data-collapsed', 'true');
    await page.reload();
    await expect(page.getByTestId('desktop-sidebar')).toHaveAttribute('data-collapsed', 'true');
    await page.getByRole('button', { name: /Expand sidebar/i }).click();

    // Quick navigation command palette
    await page.getByRole('button', { name: /Open quick navigation/i }).click();
    await expect(page.getByRole('dialog', { name: /Quick navigation/i })).toBeVisible();
    await page.keyboard.press('Escape');

    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.failedRequests).toEqual([]);
  });

  test('regression demo forecast, custom 168h CSV, invalid rejection, export, local history & parity', async ({ page, request }) => {
    const monitors = attachRuntimeMonitors(page);
    await page.goto('/air-quality');
    await expect(page.getByRole('heading', { name: /^Air Quality Intelligence$/i })).toBeVisible();
    await expect(page.getByText(/Historical Forecast/i).first()).toBeVisible();

    const [demoResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/v1/predict/regression') && r.request().method() === 'POST'),
      page.getByRole('button', { name: /Run Forecast/i }).click(),
    ]);
    expect(demoResp.status()).toBe(200);
    const demoJson = await demoResp.json();
    expect(Math.abs(demoJson.prediction - PARITY.regression.direct_prediction)).toBeLessThan(1e-9);
    await expect(page.getByTestId('regression-prediction-value')).toContainText('127.09');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'result_01_regression.png'), fullPage: true });

    // Export JSON download check
    const downloadPromise = page.waitForEvent('download');
    await page.getByRole('button', { name: /^JSON$/i }).click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toContain('ecovision-air-quality');

    // Invalid history rejected cleanly
    await page.getByRole('button', { name: /Custom Observation/i }).click();
    await page.getByLabel(/168-Hour Preceding History/i).fill('timestamp,pm25,pm10,pm25\n2015-06-01 11:00:00,10,20,10');
    await page.getByRole('button', { name: /Validate History/i }).click();
    await expect(page.getByText(/duplicate header/i)).toBeVisible();

    // Valid custom 168h CSV from real published example
    const exJson = await (await request.get('/api/v1/datasets/regression/examples')).json();
    const realEx = exJson.examples[0].input;
    const csvLines = ['timestamp,pm25,pm10'];
    for (const row of realEx.history) {
      csvLines.push(`${row.timestamp},${row.pm25 ?? ''},${row.pm10 ?? ''}`);
    }
    await page.locator('#reg-station').selectOption(realEx.station);
    await page.locator('#reg-timestamp').fill(realEx.timestamp);
    for (const key of ['pm25', 'pm10', 'so2', 'no2', 'co', 'o3', 'temp', 'pres', 'dewp', 'rain', 'wspm']) {
      await page.locator(`#reg-${key}`).fill(realEx[key] === null ? '' : String(realEx[key]));
    }
    await page.locator('#reg-wd').selectOption(realEx.wd ?? '');
    await page.getByLabel(/168-Hour Preceding History/i).fill(csvLines.join('\n'));
    await page.getByRole('button', { name: /Validate History/i }).click();
    await expect(page.getByText(/168\/168 consecutive hours verified/i)).toBeVisible();

    const [customResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/v1/predict/regression') && r.request().method() === 'POST'),
      page.getByRole('button', { name: /Predict Next-Hour PM2\.5/i }).click(),
    ]);
    expect(customResp.status()).toBe(200);
    const customJson = await customResp.json();
    expect(Math.abs(customJson.prediction - PARITY.regression.direct_prediction)).toBeLessThan(1e-9);
    expect(customJson.history_hours_used).toBe(168);

    // Local prediction history populated on Dashboard & clearable
    await page.goto('/');
    await expect(page.getByRole('region', { name: 'Local prediction history' }).getByText(/127\.09 µg\/m³/i).first()).toBeVisible();
    await page.getByRole('button', { name: /Clear history/i }).click();
    await expect(page.getByText(/No completed predictions yet/i)).toBeVisible();

    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.failedRequests).toEqual([]);
  });

  test('forest intelligence example prediction, manual choices, searchable soils & parity', async ({ page }) => {
    const monitors = attachRuntimeMonitors(page);
    await page.goto('/forest-cover');
    await expect(page.getByRole('heading', { name: /^Forest Intelligence$/i })).toBeVisible();

    expect(await page.locator('#clf-wilderness option').count()).toBe(4);
    expect(await page.locator('#clf-soil option').count()).toBe(40);

    const [resp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/v1/predict/classification') && r.request().method() === 'POST'),
      page.getByRole('button', { name: /Predict Forest Cover/i }).click(),
    ]);
    expect(resp.status()).toBe(200);
    const json = await resp.json();
    expect(json.predicted_label).toBe(PARITY.classification.direct_label);
    expect(json.predicted_class_id).toBe(PARITY.classification.api_class_id);
    await expect(page.getByTestId('forest-predicted-label')).toHaveText('Aspen');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'result_02_classification.png'), fullPage: true });

    await page.getByPlaceholder(/Filter by ID or description/i).fill('29');
    expect(await page.locator('#clf-soil option').count()).toBeGreaterThanOrEqual(1);
    await page.locator('#clf-Elevation').fill('2800');
    const [manualResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/v1/predict/classification') && r.request().method() === 'POST'),
      page.getByRole('button', { name: /Predict Forest Cover/i }).click(),
    ]);
    expect(manualResp.status()).toBe(200);

    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.failedRequests).toEqual([]);
  });

  test('AI Plant Scanner parity (incl. sample 2 misclassification), scanning stop & invalid file rejection', async ({ page }) => {
    const monitors = attachRuntimeMonitors(page, true);
    const sample1 = resolveVerifiedSample(
      PARITY.images_sample_1.dataset_relative_path,
      PARITY.images_sample_1.sha256_verified_against_manifest,
    );
    const sample2 = resolveVerifiedSample(
      PARITY.images_sample_2.dataset_relative_path,
      PARITY.images_sample_2.sha256_verified_against_manifest,
    );

    await page.goto('/plant-disease');
    await expect(page.getByRole('heading', { name: /^AI Plant Scanner$/i })).toBeVisible();
    await expect(page.getByText(/Lab-Trained Model/i)).toBeVisible();

    // Verify canonical sample 1 identity explicitly (Apple___Apple_scab, 0.14556820512820512)
    expect(path.basename(sample1)).toBe('03eccb1a-0368-4ac7-9f48-7546037b775a___FREC_Scab 3334.JPG');
    await page.locator('#leaf-image-input').setInputFiles(sample1);
    const [s1Resp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/v1/predict/images') && r.request().method() === 'POST'),
      page.getByRole('button', { name: /Predict Plant Disease/i }).click(),
    ]);
    expect(s1Resp.status()).toBe(200);
    const s1Json = await s1Resp.json();
    expect(s1Json.prediction.class_name).toBe('Apple___Apple_scab');
    expect(s1Json.prediction.class_name).toBe(PARITY.images_sample_1.direct_class_name);
    expect(Math.abs(s1Json.prediction.confidence - PARITY.images_sample_1.direct_confidence)).toBeLessThan(1e-9);
    await expect(page.getByTestId('image-confidence-value')).toContainText('14.56%');
    // Scanning overlay must stop immediately after completion
    await expect(page.getByTestId('plant-scanning-overlay')).toHaveCount(0);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'result_03_plant_scanner_sample1.png'), fullPage: true });

    // Verify canonical sample 2 identity explicitly (preserved real misclassification)
    expect(path.basename(sample2)).toBe('0395b847-2c73-4674-826f-33a6afb5b4fe___FREC_Scab 3287.JPG');
    await page.locator('#leaf-image-input').setInputFiles(sample2);
    const [s2Resp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/v1/predict/images') && r.request().method() === 'POST'),
      page.getByRole('button', { name: /Predict Plant Disease/i }).click(),
    ]);
    expect(s2Resp.status()).toBe(200);
    const s2Json = await s2Resp.json();
    expect(s2Json.prediction.class_name).toBe('Tomato___Tomato_Yellow_Leaf_Curl_Virus');
    expect(s2Json.prediction.class_name).toBe(PARITY.images_sample_2.direct_class_name);
    expect(Math.abs(s2Json.prediction.confidence - PARITY.images_sample_2.direct_confidence)).toBeLessThan(1e-9);
    await expect(page.getByTestId('image-confidence-value')).toContainText('12.25%');
    await expect(page.getByTestId('plant-scanning-overlay')).toHaveCount(0);

    await page.locator('#leaf-image-input').setInputFiles({
      name: 'not_an_image.txt',
      mimeType: 'text/plain',
      buffer: Buffer.from('plain text payload'),
    });
    await expect(page.getByText(/Unsupported file type/i)).toBeVisible();

    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.pageErrors).toEqual([]);
  });

  test('model analytics 6/6/3 families, sortable table, data explorer R1/R3 lazy figures & attribution', async ({ page }) => {
    const monitors = attachRuntimeMonitors(page);

    await page.goto('/performance');
    await expect(page.getByRole('heading', { name: /^Model Analytics$/i })).toBeVisible();
    await expect(page.getByText('6/6 families')).toBeVisible();
    await expect(page.getByText(/Reference Baselines/i)).toBeVisible();

    // UX06 FIX-01: Metric label stays on one line and selector has sensible width
    const metricLabel = page.locator('label[for="reg-metric-select"]');
    const labelLineCount = await metricLabel.evaluate((el) => {
      const range = document.createRange();
      range.selectNodeContents(el);
      return range.getClientRects().length;
    });
    expect(labelLineCount).toBe(1);
    const selectBox = await page.locator('#reg-metric-select').boundingBox();
    expect(selectBox?.width ?? 0).toBeGreaterThanOrEqual(180);

    // UX06 FIX-05: Test legend swatch must match green series (never default #000000 black)
    const testSwatchFill = await page.evaluate(() => {
      const items = Array.from(document.querySelectorAll('.recharts-legend-item'));
      const testItem = items.find((item) => item.textContent?.trim() === 'Test');
      const pathEl = testItem?.querySelector('path.recharts-legend-icon');
      return pathEl ? window.getComputedStyle(pathEl).fill : null;
    });
    expect(testSwatchFill).not.toBeNull();
    expect(testSwatchFill).not.toBe('rgb(0, 0, 0)');
    await expect(page.getByText(/Zero-based vertical axis/i)).toBeVisible();

    await page.getByRole('button', { name: /Inspect comparison chart fullscreen/i }).click();
    await expect(page.getByRole('dialog', { name: /Fullscreen comparison chart/i })).toBeVisible();
    await page.keyboard.press('Escape');

    await page.getByRole('tab', { name: /Forest Cover/i }).click();
    await expect(page.getByText('6/6 families')).toBeVisible();
    const clfLabelLineCount = await page.locator('label[for="clf-metric-select"]').evaluate((el) => {
      const range = document.createRange();
      range.selectNodeContents(el);
      return range.getClientRects().length;
    });
    expect(clfLabelLineCount).toBe(1);
    await page.getByRole('tab', { name: /Plant Disease/i }).click();
    await expect(page.getByText('3/3 families')).toBeVisible();

    await page.goto('/datasets');
    await expect(page.getByText(/full_rows: 0/i)).toBeVisible();
    // Central CP05-R3 fix preserved: scroll every lazy-loaded figure into view & verify decoded pixels
    const figures = page.locator('figure img');
    await expect.poll(() => figures.count()).toBeGreaterThan(0);
    const imgCount = await figures.count();
    for (let i = 0; i < imgCount; i += 1) {
      const figure = figures.nth(i);
      await figure.scrollIntoViewIfNeeded();
      const source = await figure.getAttribute('src');
      await expect
        .poll(
          () =>
            figure.evaluate(
              (element: HTMLImageElement) =>
                element.complete && element.naturalWidth > 0 && element.naturalHeight > 0,
            ),
          { message: `Published figure must load successfully: ${source}`, timeout: 15000 },
        )
        .toBe(true);
    }
    const brokenImgs = await figures.evaluateAll(
      (elements) =>
        elements.filter((element) => {
          const image = element as HTMLImageElement;
          return !image.complete || image.naturalWidth === 0 || image.naturalHeight === 0;
        }).length,
    );
    expect(brokenImgs).toBe(0);

    // Structured attribution & scalar Covertype notes (CP05-R1) inside collapsible panel
    await page.getByRole('button', { name: /Source Attribution, License & Quality Metadata/i }).click();
    await expect(page.getByText(/Beijing Multi-Site/i).first()).toBeVisible();

    await page.getByRole('tab', { name: /UCI Covertype/i }).click();
    await expect(page.getByText(/Before: 0/i)).toBeVisible();
    await page.getByRole('tab', { name: /PlantVillage/i }).click();
    await expect(page.getByText(/54,284/i)).toBeVisible();

    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.failedRequests).toEqual([]);
  });

  test('responsive overflow checks at 1920/1440/1280/1024/768/390/360px, scroll reset, Ready badge, mobile drawer & reduced motion', async ({ page }) => {
    const monitors = attachRuntimeMonitors(page);

    await page.emulateMedia({ reducedMotion: 'reduce' });
    for (const width of [1920, 1440, 1280, 1024, 768, 390, 360]) {
      await page.setViewportSize({ width, height: 844 });
      await page.goto('/');
      await expect(page.getByRole('heading', { name: /^Environmental Intelligence$/i })).toBeVisible();
      await assertNoHorizontalOverflow(page, `dashboard width ${width}`);
      if (width === 1440) {
        // UX06 FIX-03: concise presentation titles present
        await expect(page.getByRole('heading', { level: 3, name: 'Air Quality Forecasting' })).toBeVisible();
        await expect(page.getByRole('heading', { level: 3, name: 'Forest Cover Classification' })).toBeVisible();
        await expect(page.getByRole('heading', { level: 3, name: 'Plant Disease Detection' })).toBeVisible();
        // UX06 FIX-02: measure the actual text of all three engine badges.
        // A DOM Range over an entire sidebar status also includes its decorative
        // dot's box, so multiple rectangles need not mean multiple text lines.
        const readyBadges = page.getByRole('region', { name: 'Intelligence engines' })
          .getByText('Ready', { exact: true });
        await expect(readyBadges).toHaveCount(3);
        for (let i = 0; i < 3; i += 1) {
          const badge = readyBadges.nth(i);
          await expect(badge).toBeVisible();
          const measurement = await badge.evaluate((element) => {
            const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
            const rects: DOMRect[] = [];
            while (walker.nextNode()) {
              const node = walker.currentNode;
              if (!node.textContent?.trim()) continue;
              const range = document.createRange();
              range.selectNodeContents(node);
              rects.push(...Array.from(range.getClientRects()).filter((r) => r.width > 0 && r.height > 0));
            }
            const bounds = element.getBoundingClientRect();
            const lines = rects.reduce<number[]>((tops, rect) => {
              if (!tops.some((top) => Math.abs(top - rect.top) <= 1)) tops.push(rect.top);
              return tops;
            }, []);
            return {
              lines: lines.length,
              clipped: rects.some((r) => r.left < bounds.left - 1 || r.right > bounds.right + 1
                || r.top < bounds.top - 1 || r.bottom > bounds.bottom + 1),
              whiteSpace: getComputedStyle(element).whiteSpace,
            };
          });
          expect(measurement, `Engine Ready badge ${i + 1}`).toEqual({
            lines: 1, clipped: false, whiteSpace: 'nowrap',
          });
        }
      }
      if (width === 390) {
        await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'mobile_01_dashboard.png'), fullPage: true });
      }
    }

    // UX06 FIX-04: route-to-route navigation after scrolling opens at top with heading clear of sticky header
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/');
    await expect(page.getByRole('heading', { name: /^Environmental Intelligence$/i })).toBeVisible();
    await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    await page.getByRole('link', { name: /Model Analytics/i }).first().click();
    await expect(page.getByRole('heading', { name: /^Model Analytics$/i })).toBeVisible();
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBeLessThanOrEqual(4);
    const clearance = await page.evaluate(() => {
      const header = document.querySelector('header');
      const h1 = document.querySelector('main h1');
      if (!header || !h1) return -1;
      return h1.getBoundingClientRect().top - header.getBoundingClientRect().bottom;
    });
    expect(clearance).toBeGreaterThanOrEqual(0);

    // Mobile drawer navigation
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole('button', { name: /Open navigation menu/i }).click();
    await expect(page.getByRole('dialog', { name: /Mobile navigation/i })).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog', { name: /Mobile navigation/i })).toBeHidden();

    await page.getByRole('button', { name: /Open navigation menu/i }).click();
    await page.getByRole('dialog').getByRole('link', { name: /Plant Scanner/i }).click();
    await expect(page.getByRole('heading', { name: /^AI Plant Scanner$/i })).toBeVisible();
    await assertNoHorizontalOverflow(page, 'plant-disease mobile 390');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'mobile_02_plant_scanner.png'), fullPage: true });

    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.failedRequests).toEqual([]);
  });
});
