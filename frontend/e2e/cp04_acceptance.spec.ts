/**
 * EcoVision A5.1/A5.2 — Consolidated CP03 & CP04 Browser Acceptance Suite.
 *
 * Complements `e2e/ecovision.spec.ts` (preserved unmodified) with targeted
 * real-browser checks for:
 *   - Default-disabled CP03 uncertainty policy vs Mode B experimental t=0.20
 *   - Scientific limitations disclosures & non-universal 91.78% caveat
 *   - All 3 CP04 local dataset workspaces (configured required when
 *     ECOVISION_REQUIRE_LOCAL_DATASETS=true; otherwise validates active state)
 *   - Record selection, random selection, thumbnails, auto-population,
 *     actual-vs-predicted comparison, and target-leakage prevention
 *   - Export JSON/CSV download inspection (no raw_backend_* or diagnosis leak
 *     when abstained) & Dashboard prediction history
 *   - Desktop (1440px) & mobile (390px) overflow + console/runtime errors
 *
 * Windows CMD execution (Mode A — default disabled uncertainty, all 3 datasets required):
 *   set ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=false
 *   set ECOVISION_ENABLE_LOCAL_DATASET_BROWSER=true
 *   set ECOVISION_REQUIRE_LOCAL_DATASETS=true
 *   set PLAYWRIGHT_CHANNEL=chrome
 *   npm run test:e2e
 *
 * Windows CMD execution (Mode B — experimental t=0.20 uncertainty, accepted sample required):
 *   set ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED=true
 *   set ECOVISION_EXPECT_EXPERIMENTAL_UNCERTAINTY=true
 *   set ECOVISION_REQUIRE_LOCAL_DATASETS=true
 *   set ECOVISION_REQUIRE_ACCEPTED_SAMPLE=true
 *   set ECOVISION_ACCEPTED_PLANT_SAMPLE=<PATH_TO_VERIFIED_ACCEPTED_SAMPLE_GE_0.20>
 *   set PLAYWRIGHT_CHANNEL=chrome
 *   npx playwright test e2e/cp04_acceptance.spec.ts
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type Page } from '@playwright/test';

const CURRENT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(CURRENT_DIR, '..', '..');
const PARITY_PATH = path.join(REPO_ROOT, 'docs', 'evidence', 'A4', 'CP01', 'direct_inference_parity.json');
const EXPECT_EXPERIMENTAL = process.env.ECOVISION_EXPECT_EXPERIMENTAL_UNCERTAINTY === 'true';
const REQUIRE_LOCAL_DATASETS = process.env.ECOVISION_REQUIRE_LOCAL_DATASETS === 'true';
const REQUIRE_ACCEPTED_SAMPLE = process.env.ECOVISION_REQUIRE_ACCEPTED_SAMPLE === 'true';

const FORBIDDEN_ABSTAINED_EXPORT_KEYS = [
  'class_id',
  'class_name',
  'plant',
  'disease',
  'is_healthy',
  'raw_backend_class_id',
  'raw_backend_class_name',
  'raw_backend_plant',
  'raw_backend_disease',
  'raw_backend_is_healthy',
  'dataset_ground_truth_class',
];

interface ParityManifest {
  images_sample_1: {
    dataset_relative_path: string;
  };
}

const PARITY = JSON.parse(fs.readFileSync(PARITY_PATH, 'utf-8')) as ParityManifest;

function resolveSample1Path(): string | null {
  const candidates = [
    path.join(REPO_ROOT, 'data', 'plant_disease', 'plantvillage', 'raw', 'color'),
    ...(process.env.ECOVISION_VERIFIED_IMAGE_SAMPLE_DIR
      ? [path.resolve(process.env.ECOVISION_VERIFIED_IMAGE_SAMPLE_DIR)]
      : []),
    path.join(REPO_ROOT, 'data', 'plant_disease', 'verified_samples'),
  ];
  for (const root of candidates) {
    const full = path.join(root, ...PARITY.images_sample_1.dataset_relative_path.split('/'));
    if (fs.existsSync(full) && fs.statSync(full).isFile()) return full;
  }
  return null;
}

async function assertNoHorizontalOverflow(page: Page, label: string) {
  await expect
    .poll(async () => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), {
      message: `Horizontal overflow: ${label}`,
    })
    .toBeLessThanOrEqual(1);
}

function attachMonitors(page: Page, allow4xx = false) {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  const badResponses: string[] = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('pageerror', (err) => pageErrors.push(err.message));
  page.on('response', (resp) => {
    if (resp.status() >= 400 && !(allow4xx && resp.status() < 500)) {
      badResponses.push(`${resp.status()} ${resp.url()}`);
    }
  });
  return { consoleErrors, pageErrors, badResponses };
}

test.describe('EcoVision A5.1 CP03/CP04 Integrated Acceptance', () => {
  test('Plant Scanner local browser, scientific limitations panel, templates, no path leaks & responsiveness', async ({
    page,
    request,
  }) => {
    const monitors = attachMonitors(page);

    const schemaJson = await (await request.get('/api/v1/models/images/schema')).json();
    const policy = schemaJson.extra?.uncertainty_policy;
    expect(policy?.production_activation_authorized).toBe(false);
    if (!EXPECT_EXPERIMENTAL) {
      expect(policy?.experimental_enabled).toBe(false);
      expect(policy?.policy_active).toBe(false);
    }

    const plantStatus = await (await request.get('/api/v1/local-datasets/images/status')).json();
    expect(JSON.stringify(plantStatus)).not.toMatch(/[A-Za-z]:\\\\EcoVision-Local/i);
    if (REQUIRE_LOCAL_DATASETS) {
      expect(plantStatus.available, 'PlantVillage local dataset must be available when ECOVISION_REQUIRE_LOCAL_DATASETS=true').toBe(true);
    }

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/plant-disease');
    await expect(page.getByRole('tab', { name: /Upload Your Own Image/i })).toHaveAttribute('aria-selected', 'true');

    // Scientific limitations panel discloses 14 crops & non-universal 91.78% caveat.
    await page.getByRole('button', { name: /Supported Plant Scope & Validation Limitations/i }).click();
    await expect(page.getByText(/80\.92%/i)).toBeVisible();
    await expect(page.getByText(/91\.78%/i).first()).toBeVisible();
    await expect(page.getByText(/74\.62%/i).first()).toBeVisible();
    await expect(page.getByText(/applies only to/i)).toBeVisible();
    await expect(page.getByText(/universal disease classification/i)).toBeVisible();

    // Switch to Browse Local Dataset tab.
    await page.getByRole('tab', { name: /Browse Local Dataset/i }).click();
    if (plantStatus.available) {
      const browser = page.getByTestId('plant-local-browser');
      await expect(browser).toBeVisible();
      await expect(browser.getByText(/interactive testing only/i)).toBeVisible();
      await expect(browser).not.toContainText(/EcoVision-Local/i);

      // Thumbnail grid & random sample selection.
      await expect.poll(() => browser.locator('img').count()).toBeGreaterThan(0);
      await browser.getByRole('button', { name: /Random From All Classes/i }).click();
      await expect(page.getByTestId('plant-selected-local-record')).toBeVisible();

      const [predResp] = await Promise.all([
        page.waitForResponse(
          (r) => r.url().includes('/api/v1/local-datasets/images/records/') && r.url().endsWith('/predict'),
        ),
        page.getByRole('button', { name: /Predict Selected Image/i }).click(),
      ]);
      expect(predResp.status()).toBe(200);
      const predJson = await predResp.json();
      expect(JSON.stringify(predJson)).not.toMatch(/[A-Za-z]:\\\\EcoVision-Local/i);

      const card = page.getByTestId('dataset-comparison-card');
      await expect(card).toBeVisible();
      if (predJson.prediction_response?.uncertainty?.abstained) {
        await expect(page.getByTestId('image-uncertain-panel')).toBeVisible();
        await expect(card).toContainText(/Withheld \(Abstained\)/i);

        // Verify local-dataset abstained JSON export suppresses all diagnosis fields.
        const localJsonPromise = page.waitForEvent('download');
        await page.getByRole('button', { name: /^JSON$/i }).click();
        const localJsonPath = await (await localJsonPromise).path();
        expect(localJsonPath).not.toBeNull();
        const localExport = JSON.parse(fs.readFileSync(localJsonPath!, 'utf-8'));
        expect(localExport.uncertainty_abstained).toBe(true);
        expect(localExport.diagnosis_suppressed).toBe(true);
        for (const key of FORBIDDEN_ABSTAINED_EXPORT_KEYS) {
          expect(localExport[key], `local abstained export must omit ${key}`).toBeUndefined();
        }
      } else {
        await expect(card).toContainText(/Single Sample/i);
      }
    } else {
      await expect(page.getByTestId('local-dataset-unavailable')).toBeVisible();
      // CP05A: scope to the unavailable-dataset card — the env var name appears
      // twice inside it (code chip + hint sentence), so a page-level getByText
      // is ambiguous under strict mode.
      await expect(page.getByTestId('local-dataset-unavailable')).toContainText(/ECOVISION_LOCAL_PLANT_DATASET_DIR/i);
      await page.getByRole('button', { name: /Switch to Upload Your Own Image/i }).click();
      await expect(page.getByText(/Drop a leaf photograph here to scan/i)).toBeVisible();
    }

    await assertNoHorizontalOverflow(page, 'plant-disease desktop 1440');
    await page.setViewportSize({ width: 390, height: 844 });
    await assertNoHorizontalOverflow(page, 'plant-disease mobile 390');

    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.badResponses).toEqual([]);
  });

  test('Air Quality local 168h history, target-leakage rejection, templates & comparison card', async ({
    page,
    request,
  }) => {
    const monitors = attachMonitors(page);
    const aqStatus = await (await request.get('/api/v1/local-datasets/regression/status')).json();
    expect(JSON.stringify(aqStatus)).not.toMatch(/[A-Za-z]:\\\\EcoVision-Local/i);
    if (REQUIRE_LOCAL_DATASETS) {
      expect(aqStatus.available, 'Beijing Air Quality local dataset must be available when ECOVISION_REQUIRE_LOCAL_DATASETS=true').toBe(true);
    }

    // Templates always available and free of future/target fields.
    const tplJsonResp = await request.get('/api/v1/local-datasets/regression/templates/json');
    expect(tplJsonResp.status()).toBe(200);
    const tplJson = await tplJsonResp.json();
    expect(tplJson.history.length).toBe(168);
    expect(tplJson).not.toHaveProperty('target_pm25_next_hour');
    expect(tplJson).not.toHaveProperty('actual_next_hour_pm25');

    const tplCsvResp = await request.get('/api/v1/local-datasets/regression/templates/csv');
    expect(tplCsvResp.status()).toBe(200);
    expect((await tplCsvResp.text()).trim().split(/\r?\n/).length).toBe(169);

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/air-quality');
    await page.getByRole('button', { name: /Browse Local History/i }).click();

    if (aqStatus.available) {
      await expect(page.getByTestId('air-local-history-browser')).toBeVisible();
      await page.getByRole('button', { name: /Random Historical Sequence/i }).click();
      await expect(page.getByTestId('air-selected-local-sequence')).toBeVisible();

      let outgoingBody: Record<string, unknown> | null = null;
      const [predResp] = await Promise.all([
        page.waitForResponse((r) => {
          if (r.url().includes('/api/v1/predict/regression') && r.request().method() === 'POST') {
            outgoingBody = r.request().postDataJSON() as Record<string, unknown>;
            return true;
          }
          return false;
        }),
        page.getByRole('button', { name: /Run Forecast/i }).click(),
      ]);
      expect(predResp.status()).toBe(200);
      expect(outgoingBody).not.toHaveProperty('actual_next_hour_pm25');
      expect(outgoingBody).not.toHaveProperty('target_pm25_next_hour');
      await expect(page.getByTestId('dataset-comparison-card')).toContainText(/Abs Error:/i);
    } else {
      await expect(page.getByTestId('local-dataset-unavailable')).toBeVisible();
      await expect(page.getByTestId('local-dataset-unavailable')).toContainText(/ECOVISION_LOCAL_AIR_QUALITY_DIR/i);
    }

    // Verify Custom Observation template links + target-leakage rejection on JSON import.
    await page.getByRole('button', { name: /Custom Observation/i }).click();
    await expect(page.getByRole('link', { name: /CSV Template/i })).toHaveAttribute(
      'href',
      '/api/v1/local-datasets/regression/templates/csv',
    );
    await expect(page.getByRole('link', { name: /JSON Template/i })).toHaveAttribute(
      'href',
      '/api/v1/local-datasets/regression/templates/json',
    );
    await page.locator('input[type="file"][accept*=".json"]').setInputFiles({
      name: 'leaked_target.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify({ ...tplJson, target_pm25_next_hour: 999 })),
    });
    await expect(page.getByText(/Rejected JSON containing target\/future key/i)).toBeVisible();

    await assertNoHorizontalOverflow(page, 'air-quality desktop 1440');
    await page.setViewportSize({ width: 390, height: 844 });
    await assertNoHorizontalOverflow(page, 'air-quality mobile 390');

    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.badResponses).toEqual([]);
  });

  test('Forest Cover local records, auto-populate, no target leakage, edit clears ground truth & templates', async ({
    page,
    request,
  }) => {
    const monitors = attachMonitors(page);
    const clfStatus = await (await request.get('/api/v1/local-datasets/classification/status')).json();
    expect(JSON.stringify(clfStatus)).not.toMatch(/[A-Za-z]:\\\\EcoVision-Local/i);
    if (REQUIRE_LOCAL_DATASETS) {
      expect(clfStatus.available, 'UCI Covertype local dataset must be available when ECOVISION_REQUIRE_LOCAL_DATASETS=true').toBe(true);
    }

    const tplJsonResp = await request.get('/api/v1/local-datasets/classification/templates/json');
    expect(tplJsonResp.status()).toBe(200);
    const tplJson = await tplJsonResp.json();
    expect(tplJson).not.toHaveProperty('Cover_Type');

    const tplCsvResp = await request.get('/api/v1/local-datasets/classification/templates/csv');
    expect(tplCsvResp.status()).toBe(200);
    expect(await tplCsvResp.text()).not.toContain('Cover_Type');

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/forest-cover');
    await page.getByRole('button', { name: /Browse Local Covertype Dataset/i }).click();

    if (clfStatus.available) {
      await expect(page.getByTestId('forest-local-browser')).toBeVisible();
      await page.getByRole('button', { name: /Random \(All\)/i }).click();
      await expect(page.getByText(/Loaded record/i)).toBeVisible();

      let outgoing: Record<string, unknown> | null = null;
      const [predResp] = await Promise.all([
        page.waitForResponse((r) => {
          if (r.url().includes('/api/v1/predict/classification') && r.request().method() === 'POST') {
            outgoing = r.request().postDataJSON() as Record<string, unknown>;
            return true;
          }
          return false;
        }),
        page.getByRole('button', { name: /Predict Forest Cover/i }).click(),
      ]);
      expect(predResp.status()).toBe(200);
      expect(outgoing).not.toHaveProperty('Cover_Type');

      const card = page.getByTestId('dataset-comparison-card');
      await expect(card).toContainText(/Split: Unknown/i);
      await expect(card).toContainText(/Single Sample/i);

      // Editing any field clears dataset ground truth so modified input is not scored.
      await page.locator('#clf-Elevation').fill('2750');
      await page.getByRole('button', { name: /Predict Forest Cover/i }).click();
      await expect(page.getByTestId('dataset-comparison-card')).toContainText(/Not Scored \(No Ground Truth\)/i);
    } else {
      await expect(page.getByTestId('local-dataset-unavailable')).toBeVisible();
      await expect(page.getByTestId('local-dataset-unavailable')).toContainText(/ECOVISION_LOCAL_FOREST_DATA_PATH/i);
    }

    // Importing a custom file containing Cover_Type strips the target cleanly.
    await page.locator('input[type="file"][accept*=".csv,.json"]').setInputFiles({
      name: 'custom_with_target.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify({ ...tplJson, Cover_Type: 7 })),
    });
    await expect(page.getByText(/target column removed to prevent leakage/i)).toBeVisible();

    await assertNoHorizontalOverflow(page, 'forest-cover desktop 1440');
    await page.setViewportSize({ width: 390, height: 844 });
    await assertNoHorizontalOverflow(page, 'forest-cover mobile 390');

    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.badResponses).toEqual([]);
  });

  test('Mode B experimental uncertainty: abstention export, history & optional accepted sample', async ({
    page,
    request,
  }) => {
    test.skip(!EXPECT_EXPERIMENTAL, 'Set ECOVISION_EXPECT_EXPERIMENTAL_UNCERTAINTY=true for Mode B execution.');

    const monitors = attachMonitors(page);
    const schema = await (await request.get('/api/v1/models/images/schema')).json();
    expect(schema.extra.uncertainty_policy.experimental_enabled).toBe(true);
    expect(schema.extra.uncertainty_policy.policy_active).toBe(true);
    expect(schema.extra.uncertainty_policy.threshold).toBe(0.2);

    const sample1 = resolveSample1Path();
    test.skip(!sample1, 'Verified sample 3334.JPG not present locally.');

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/plant-disease');
    await expect(page.getByTestId('experimental-mode-badge')).toBeVisible();

    // Below-threshold abstention check (3334.JPG, raw vote share ~14.56% < 0.20).
    await page.locator('#leaf-image-input').setInputFiles(sample1!);
    await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/v1/predict/images') && r.request().method() === 'POST'),
      page.getByRole('button', { name: /Predict Plant Disease/i }).click(),
    ]);
    await expect(page.getByTestId('image-uncertain-panel')).toBeVisible();
    await expect(page.getByTestId('image-confidence-value')).toContainText('14.56%');
    await expect(page.getByTestId('dataset-comparison-card')).toContainText(/Not Scored \(No Ground Truth\)/i);

    // Export JSON & CSV inspection: uncertainty decision separate & zero predicted or raw diagnosis leaked.
    const jsonDownloadPromise = page.waitForEvent('download');
    await page.getByRole('button', { name: /^JSON$/i }).click();
    const jsonDownload = await jsonDownloadPromise;
    const jsonPath = await jsonDownload.path();
    expect(jsonPath).not.toBeNull();
    const exportedText = fs.readFileSync(jsonPath!, 'utf-8');
    const exportedJson = JSON.parse(exportedText);
    expect(exportedJson.uncertainty_abstained).toBe(true);
    expect(exportedJson.uncertainty_decision).toBe('abstained_low_confidence');
    expect(exportedJson.diagnosis_suppressed).toBe(true);
    expect(exportedJson.confidence_raw).toBeCloseTo(0.1456, 3);
    for (const key of FORBIDDEN_ABSTAINED_EXPORT_KEYS) {
      expect(exportedJson[key], `abstained JSON export must omit ${key}`).toBeUndefined();
    }
    expect(exportedText).not.toMatch(/Apple___Apple_scab|Apple scab/i);

    const csvDownloadPromise = page.waitForEvent('download');
    await page.getByRole('button', { name: /^CSV$/i }).click();
    const csvDownload = await csvDownloadPromise;
    const csvPath = await csvDownload.path();
    expect(csvPath).not.toBeNull();
    const csvText = fs.readFileSync(csvPath!, 'utf-8');
    const csvHeaderCols = csvText.trim().split(/\r?\n/)[0].split(',');
    expect(csvHeaderCols).toContain('uncertainty_abstained');
    for (const key of FORBIDDEN_ABSTAINED_EXPORT_KEYS) {
      expect(csvHeaderCols, `abstained CSV export must omit ${key}`).not.toContain(key);
    }
    expect(csvText).not.toMatch(/Apple___Apple_scab|Apple scab/i);

    // Dashboard history records Uncertain (Abstained).
    await page.goto('/');
    await expect(page.getByRole('region', { name: 'Local prediction history' })).toContainText(
      /Uncertain \(Abstained\)/i,
    );

    // Accepted prediction check (required when ECOVISION_REQUIRE_ACCEPTED_SAMPLE=true).
    const acceptedPath = process.env.ECOVISION_ACCEPTED_PLANT_SAMPLE;
    const acceptedPresent = Boolean(acceptedPath && fs.existsSync(acceptedPath));
    if (REQUIRE_ACCEPTED_SAMPLE) {
      expect(
        acceptedPresent,
        'ECOVISION_ACCEPTED_PLANT_SAMPLE must point to an existing verified accepted image (>= 0.20) when ECOVISION_REQUIRE_ACCEPTED_SAMPLE=true',
      ).toBe(true);
    }
    if (acceptedPresent) {
      await page.goto('/plant-disease');
      await page.locator('#leaf-image-input').setInputFiles(acceptedPath!);
      await Promise.all([
        page.waitForResponse((r) => r.url().includes('/api/v1/predict/images') && r.request().method() === 'POST'),
        page.getByRole('button', { name: /Predict Plant Disease/i }).click(),
      ]);
      await expect(page.getByTestId('image-experimental-banner')).toBeVisible();
      await expect(page.getByTestId('image-experimental-banner')).toContainText(/NOT guaranteed correct/i);

      const accJsonDlPromise = page.waitForEvent('download');
      await page.getByRole('button', { name: /^JSON$/i }).click();
      const accJsonPath = await (await accJsonDlPromise).path();
      expect(accJsonPath).not.toBeNull();
      const accJson = JSON.parse(fs.readFileSync(accJsonPath!, 'utf-8'));
      expect(accJson.uncertainty_abstained).toBe(false);
      expect(accJson.uncertainty_decision).toBe('accepted_prediction');
    }

    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/plant-disease');
    await assertNoHorizontalOverflow(page, 'plant-disease Mode B mobile 390');

    expect(monitors.consoleErrors).toEqual([]);
    expect(monitors.pageErrors).toEqual([]);
    expect(monitors.badResponses).toEqual([]);
  });
});
