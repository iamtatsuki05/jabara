import { defineConfig } from '@playwright/test'

// The end-to-end test builds nothing itself: `npm run e2e` builds the site first. It needs the network, because the
// page downloads Pyodide from its CDN. Set CHROME_CHANNEL=chrome to use an installed Chrome instead of Playwright's.
export default defineConfig({
  testDir: 'e2e',
  timeout: 240_000,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: 'http://127.0.0.1:4173',
    channel: process.env.CHROME_CHANNEL || undefined,
    headless: true,
  },
  webServer: {
    command: 'npx vite preview --host 127.0.0.1 --port 4173 --strictPort',
    url: 'http://127.0.0.1:4173/demo/',
    reuseExistingServer: false,
  },
})
