import { defineConfig, devices } from '@playwright/test'

const previewPort = 4174

export default defineConfig({
  testDir: './e2e',
  timeout: 60_000,
  expect: { timeout: 10_000 },
  reporter: 'list',
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL: `http://localhost:${previewPort}`,
    trace: 'off',
    screenshot: 'off',
    ...devices['Desktop Chrome'],
  },
  webServer: {
    command: 'npm run preview',
    url: `http://localhost:${previewPort}`,
    reuseExistingServer: false,
    timeout: 120_000,
  },
})
