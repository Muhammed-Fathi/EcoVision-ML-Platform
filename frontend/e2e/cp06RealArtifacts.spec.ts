/**
 * CP06 real-artifact browser acceptance (owner-local, env-gated).
 *
 * This spec is skipped unless ECOVISION_CP06_REAL_BROWSER=true and the
 * backend is already running against the genuine frozen artifacts. It never
 * uses the simulated harness. Specific supported/uncertain cases require
 * ECOVISION_CP06_SUPPORTED_IMAGE / ECOVISION_CP06_UNCERTAIN_IMAGE and a
 * centrally REVIEWED+enabled policy; CP06 does not activate the policy.
 * A corrupt-artifact browser case requires ECOVISION_CP06_CORRUPT_SERVER=true
 * and a backend started against a deliberately corrupted artifact copy
 * (see docs/A6_CP06_FINAL_EVALUATION_RUNBOOK.md).
 */
import fs from 'node:fs';
import { expect, test, type APIRequestContext, type Page } from '@playwright/test';

if (process.env.PLAYWRIGHT_EXECUTABLE_PATH) {
  test.use({
    launchOptions: {
      executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH,
      args: JSON.parse(process.env.PLAYWRIGHT_LAUNCH_ARGS ?? '[]') as string[],
    },
  });
}

const ENABLED = process.env.ECOVISION_CP06_REAL_BROWSER === 'true';
const ACCEPTANCE_IMAGE = process.env.ECOVISION_CP06_ACCEPTANCE_IMAGE;
const SUPPORTED_IMAGE = process.env.ECOVISION_CP06_SUPPORTED_IMAGE;
const UNCERTAIN_IMAGE = process.env.ECOVISION_CP06_UNCERTAIN_IMAGE;
const CORRUPT_SERVER = process.env.ECOVISION_CP06_CORRUPT_SERVER === 'true';

interface Status {
  state: 'disabled' | 'missing' | 'invalid' | 'limited' | 'ready';
  can_predict: boolean;
  components: Record<string, { status: string; detail: string }>;
}

const STATE_LABEL: Record<Status['state'], string> = {
  disabled: 'Disabled',
  missing: 'Not installed',
  invalid: 'Invalid artifacts',
  limited: 'Limited',
  ready: 'Ready',
};

async function serverStatus(request: APIRequestContext): Promise<Status> {
  const response = await request.get('/api/v1/neural-knowledge/status');
  expect(response.ok()).toBeTruthy();
  return (await response.json()) as Status;
}

function collectErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text());
  });
  page.on('pageerror', (error) => errors.push(String(error)));
  return errors;
}

async function expectNoHorizontalOverflow(page: Page) {
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), {
      timeout: 5_000,
    })
    .toBeLessThanOrEqual(1);
}

async function openNeuralView(page: Page) {
  await page.goto('/plant-disease');
  await expect(page.getByRole('heading', { name: 'AI Plant Scanner' })).toBeVisible();
  await expect(page.getByRole('button', { name: /Classical model/ })).toHaveAttribute('aria-pressed', 'true');
  await page.getByRole('button', { name: /Neural knowledge/ }).click();
  await expect(page.getByTestId('neural-state')).toBeVisible();
}

async function analyzeRealImage(page: Page, imagePath: string) {
  test.skip(!fs.existsSync(imagePath), `Acceptance image not found: ${imagePath}`);
  await page.locator('#neural-image-input').setInputFiles(imagePath);
  await page.getByRole('button', { name: 'Run Experimental Analysis' }).click();
  await expect(page.getByTestId('neural-result')).toBeVisible();
}

test.describe('CP06 real artifacts', () => {
  test.beforeEach(() => {
    test.skip(!ENABLED, 'Set ECOVISION_CP06_REAL_BROWSER=true and start the backend with real artifacts.');
  });

  test('server state is reported truthfully (disabled/missing/invalid/limited/ready)', async ({ page, request }) => {
    const errors = collectErrors(page);
    const status = await serverStatus(request);
    await openNeuralView(page);
    await expect(page.getByTestId('neural-state')).toHaveText(STATE_LABEL[status.state]);
    if (status.state === 'disabled') {
      await expect(page.getByText('ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true')).toBeVisible();
    }
    if (!status.can_predict) {
      await expect(page.locator('#neural-image-input')).toHaveCount(0);
      await expect(page.getByRole('button', { name: 'Run Experimental Analysis' })).toHaveCount(0);
    }
    await expectNoHorizontalOverflow(page);
    expect(errors).toEqual([]);
  });

  test('real acceptance image follows supported/withheld contract invariants', async ({ page, request }) => {
    test.skip(!ACCEPTANCE_IMAGE, 'Set ECOVISION_CP06_ACCEPTANCE_IMAGE to a real validation image.');
    const status = await serverStatus(request);
    test.skip(!status.can_predict, 'Server cannot predict with the configured real artifacts.');
    const errors = collectErrors(page);
    await openNeuralView(page);
    await analyzeRealImage(page, ACCEPTANCE_IMAGE as string);

    const decision = page.getByTestId('neural-decision');
    const decisionText = (await decision.textContent()) ?? '';
    if (decisionText.startsWith('Supported')) {
      const thumbnails = page.getByRole('img', { name: /^Training case:/ });
      await expect(thumbnails).toHaveCount(5);
      for (const image of await thumbnails.all()) {
        await image.scrollIntoViewIfNeeded();
        await expect.poll(() => image.evaluate((el: HTMLImageElement) => el.naturalWidth)).toBeGreaterThan(0);
      }
      const cam = page.getByRole('img', { name: 'Grad-CAM attribution overlay for the predicted class' });
      await expect.poll(() => cam.evaluate((el: HTMLImageElement) => el.naturalWidth)).toBe(224);
    } else {
      expect(decisionText.startsWith('Uncertain') || decisionText.startsWith('Unavailable')).toBeTruthy();
      await expect(page.getByTestId('neural-withheld-panel')).toBeVisible();
      await expect(page.getByTestId('neural-result').locator('img')).toHaveCount(0);
    }
    await expectNoHorizontalOverflow(page);
    expect(errors).toEqual([]);
  });

  test('real supported image shows five cases and Grad-CAM', async ({ page }) => {
    test.skip(!SUPPORTED_IMAGE, 'Set ECOVISION_CP06_SUPPORTED_IMAGE (requires REVIEWED+enabled policy).');
    const errors = collectErrors(page);
    await openNeuralView(page);
    await analyzeRealImage(page, SUPPORTED_IMAGE as string);
    await expect(page.getByTestId('neural-decision')).toHaveText('Supported · Experimental');
    await expect(page.getByRole('img', { name: /^Training case:/ })).toHaveCount(5);
    const cam = page.getByRole('img', { name: 'Grad-CAM attribution overlay for the predicted class' });
    await expect.poll(() => cam.evaluate((el: HTMLImageElement) => el.naturalWidth)).toBe(224);
    await expectNoHorizontalOverflow(page);
    expect(errors).toEqual([]);
  });

  test('real uncertain image withholds all diagnostic channels', async ({ page }) => {
    test.skip(!UNCERTAIN_IMAGE, 'Set ECOVISION_CP06_UNCERTAIN_IMAGE (requires REVIEWED+enabled policy).');
    const errors = collectErrors(page);
    await openNeuralView(page);
    await analyzeRealImage(page, UNCERTAIN_IMAGE as string);
    await expect(page.getByTestId('neural-withheld-panel')).toContainText('Uncertain');
    await expect(page.getByTestId('neural-result').locator('img')).toHaveCount(0);
    await expectNoHorizontalOverflow(page);
    expect(errors).toEqual([]);
  });

  test('corrupt-artifact server is reported invalid in the browser', async ({ page, request }) => {
    test.skip(!CORRUPT_SERVER, 'Start the backend against a corrupted artifact copy and set ECOVISION_CP06_CORRUPT_SERVER=true.');
    const status = await serverStatus(request);
    expect(status.state).toBe('invalid');
    const errors = collectErrors(page);
    await openNeuralView(page);
    await expect(page.getByTestId('neural-state')).toHaveText('Invalid artifacts');
    await expect(page.locator('#neural-image-input')).toHaveCount(0);
    await expectNoHorizontalOverflow(page);
    expect(errors).toEqual([]);
  });
});
