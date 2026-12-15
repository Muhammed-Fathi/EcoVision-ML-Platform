import { defineConfig } from '@playwright/test';

const baseURL = process.env.PLAYWRIGHT_BASE_URL || 'http://127.0.0.1:8000';
const channel = process.env.PLAYWRIGHT_CHANNEL?.trim() || undefined;
// Optional browser selection examples on Windows CMD:
//   set PLAYWRIGHT_CHANNEL=msedge && npm run test:e2e
//   set PLAYWRIGHT_CHANNEL=chrome && npm run test:e2e
//   (or run `npx playwright install chromium` once, then `npm run test:e2e`)

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  workers: 1, // Backend enforces BoundedSemaphore(1) for heavy Joblib inference.
  retries: 0,
  timeout: 90_000,
  expect: {
    timeout: 15_000,
  },
  reporter: [['list'], ['html', { open: 'never', outputFolder: 'playwright-report' }]],
  use: {
    baseURL,
    channel,
    trace: 'retain-on-failure',
    screenshot: 'off',
    video: 'off',
  },
  projects: [
    {
      name: 'desktop-chromium',
      use: {
        viewport: { width: 1440, height: 900 },
      },
    },
  ],
});
