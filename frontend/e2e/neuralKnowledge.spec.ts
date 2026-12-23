/**
 * Real-browser checks for the opt-in neural-knowledge view (A6 CP04).
 *
 * The first test runs against any server and checks that the UI reports the
 * server's actual state. The result tests run only against the SIMULATED test
 * harness (tests/neural_knowledge/service/simulated_server.py) and are skipped
 * otherwise, so no simulated output is ever exercised as a live result.
 *
 * Optional environment: PLAYWRIGHT_EXECUTABLE_PATH, PLAYWRIGHT_LAUNCH_ARGS
 * (JSON array) and NEURAL_SCREENSHOT_DIR (saves full-page PNGs there).
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { expect, test, type APIRequestContext, type Page } from '@playwright/test';

const SCREENSHOT_DIR = process.env.NEURAL_SCREENSHOT_DIR;

if (process.env.PLAYWRIGHT_EXECUTABLE_PATH) {
  test.use({
    launchOptions: {
      executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH,
      args: JSON.parse(process.env.PLAYWRIGHT_LAUNCH_ARGS ?? '[]') as string[],
    },
  });
}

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

const isSimulated = (status: Status) =>
  Object.values(status.components).some((c) => c.detail.includes('SIMULATED'));

/** Solid-colour PNG built in memory, so no image file is needed. */
function solidPng(r: number, g: number, b: number, size = 64): Buffer {
  const chunk = (type: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const out = Buffer.alloc(body.length + 8);
    out.writeUInt32BE(data.length, 0);
    body.copy(out, 4);
    out.writeUInt32BE(zlib.crc32(body) >>> 0, body.length + 4);
    return out;
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(size, 0);
  header.writeUInt32BE(size, 4);
  header.set([8, 2, 0, 0, 0], 8);
  const row = Buffer.concat([Buffer.from([0]), Buffer.from(Array(size).fill([r, g, b]).flat())]);
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', header),
    chunk('IDAT', zlib.deflateSync(Buffer.concat(Array(size).fill(row)))),
    chunk('IEND', Buffer.alloc(0)),
  ]);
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
  // Polled: layout transitions right after a viewport resize are not overflow.
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), {
      timeout: 5_000,
    })
    .toBeLessThanOrEqual(1);
}

async function screenshot(page: Page, name: string, simulated: boolean) {
  if (!SCREENSHOT_DIR) return;
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
  await page.waitForTimeout(400); // let page transitions settle
  await page.evaluate(() => window.scrollTo(0, 0));
  if (simulated) {
    // Tiled over the whole page so no crop of the image can lose the label.
    await page.evaluate(() => {
      document.getElementById('sim-watermark')?.remove();
      const tile =
        '<svg xmlns="http://www.w3.org/2000/svg" width="340" height="200">' +
        '<text x="40" y="110" transform="rotate(-24 170 100)" font-family="sans-serif" font-size="22" ' +
        'font-weight="700" fill="rgba(251,146,60,0.30)">SIMULATED TEST DATA</text></svg>';
      const overlay = document.createElement('div');
      overlay.id = 'sim-watermark';
      overlay.setAttribute(
        'style',
        `position:absolute;top:0;left:0;width:100%;height:${document.documentElement.scrollHeight}px;` +
          `pointer-events:none;z-index:9999;background-image:url("data:image/svg+xml,${encodeURIComponent(tile)}")`,
      );
      document.body.appendChild(overlay);
    });
  }
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, `${name}.png`), fullPage: true });
  if (simulated) await page.evaluate(() => document.getElementById('sim-watermark')?.remove());
}

async function openNeuralView(page: Page) {
  await page.goto('/plant-disease');
  await expect(page.getByRole('heading', { name: 'AI Plant Scanner' })).toBeVisible();
  await page.getByRole('button', { name: /Neural knowledge/ }).click();
  await expect(page.getByTestId('neural-state')).toBeVisible();
}

async function analyze(page: Page, rgb: [number, number, number]) {
  await page.locator('#neural-image-input').setInputFiles({
    name: 'synthetic.png',
    mimeType: 'image/png',
    buffer: solidPng(...rgb),
  });
  await page.getByRole('button', { name: 'Run Experimental Analysis' }).click();
  await expect(page.getByTestId('neural-result')).toBeVisible();
}

test('classical scanner stays default and the neural view reports the real server state', async ({
  page,
  request,
}) => {
  const errors = collectErrors(page);
  const status = await serverStatus(request);
  const simulated = isSimulated(status);

  await page.goto('/plant-disease');
  await expect(page.getByRole('button', { name: /Predict Plant Disease/ })).toBeVisible();
  await expect(page.getByRole('button', { name: /Classical model/ })).toHaveAttribute('aria-pressed', 'true');
  if (status.state === 'disabled') await screenshot(page, 'real-classical-default', simulated);

  await page.getByRole('button', { name: /Neural knowledge/ }).click();
  await expect(page.getByTestId('neural-state')).toHaveText(STATE_LABEL[status.state]);
  if (status.state === 'disabled') {
    await expect(page.getByText('ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true')).toBeVisible();
  }
  if (!status.can_predict) {
    await expect(page.locator('#neural-image-input')).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Run Experimental Analysis' })).toHaveCount(0);
  }
  await expectNoHorizontalOverflow(page);
  await screenshot(page, simulated ? 'sim-neural-status' : `real-neural-${status.state}`, simulated);

  await page.setViewportSize({ width: 390, height: 844 });
  await expectNoHorizontalOverflow(page);
  await screenshot(page, simulated ? 'sim-neural-status-mobile' : `real-neural-${status.state}-mobile`, simulated);
  expect(errors).toEqual([]);
});

test.describe('simulated harness results', () => {
  test.beforeEach(async ({ request }) => {
    test.skip(!isSimulated(await serverStatus(request)), 'Requires the SIMULATED test harness server.');
  });

  test('supported result shows evidence, sourced facts, attribution and export', async ({ page }) => {
    const errors = collectErrors(page);
    await openNeuralView(page);
    await analyze(page, [60, 150, 60]);

    await expect(page.getByTestId('neural-decision')).toHaveText('Supported · Experimental');
    const thumbnails = page.getByRole('img', { name: /^Training case:/ });
    await expect(thumbnails).toHaveCount(5);
    for (const image of await thumbnails.all()) {
      await image.scrollIntoViewIfNeeded(); // thumbnails load lazily
      await expect.poll(() => image.evaluate((el: HTMLImageElement) => el.naturalWidth)).toBeGreaterThan(0);
    }
    const cam = page.getByRole('img', { name: 'Grad-CAM attribution overlay for the predicted class' });
    await expect.poll(() => cam.evaluate((el: HTMLImageElement) => el.naturalWidth)).toBe(224);
    await expect(page.getByText('SIMULATED TEST FACT, not curated knowledge.')).toBeVisible();
    await expect(page.getByRole('link', { name: 'SIMULATED source' })).toHaveAttribute(
      'href',
      'https://example.org/simulated',
    );
    await expectNoHorizontalOverflow(page);
    await screenshot(page, 'sim-supported', true);

    await page.setViewportSize({ width: 390, height: 844 });
    await expectNoHorizontalOverflow(page);
    await screenshot(page, 'sim-supported-mobile', true);
    expect(errors).toEqual([]);
  });

  test('withheld result leaks nothing into the page, export or history', async ({ page }) => {
    const errors = collectErrors(page);
    await openNeuralView(page);
    await analyze(page, [40, 60, 200]);

    await expect(page.getByTestId('neural-withheld-panel')).toContainText('Uncertain');
    const result = page.getByTestId('neural-result');
    await expect(result).not.toContainText(/apple|scab|SIMULATED TEST FACT/i);
    await expect(result.locator('img')).toHaveCount(0);
    await screenshot(page, 'sim-uncertain', true);

    const downloadPromise = page.waitForEvent('download');
    await page.getByRole('button', { name: /JSON/ }).click();
    const exported = fs.readFileSync(await (await downloadPromise).path(), 'utf-8');
    expect(exported).toContain('uncertain');
    expect(exported).not.toMatch(/apple|scab|class_id|class_name|"score"/i);

    await page.goto('/');
    await expect(page.getByText('Neural Knowledge (Experimental)').first()).toBeVisible();
    await expect(page.getByText('Withheld (no diagnosis)').first()).toBeVisible();
    await expect(page.locator('body')).not.toContainText(/apple scab/i);
    await screenshot(page, 'sim-dashboard-history', true);
    expect(errors).toEqual([]);
  });
});
