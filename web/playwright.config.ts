import { defineConfig } from '@playwright/test'

// The end-to-end test builds nothing itself: `npm run e2e` builds the site first. It needs the network the first time,
// to download Pyodide from its CDN into .cache/cdn (e2e/cdn-fixture.ts). Set CHROME_CHANNEL=chrome to use an installed Chrome instead of Playwright's.
// It serves dist at / through a small server that answers 404 for a missing file, as Pages does.
// Each browser is a project: `--project=chromium` (or firefox, webkit) runs one.
const origin = 'http://127.0.0.1:4173'
export default defineConfig({
  testDir: 'e2e',
  timeout: 240_000,
  workers: 1,
  reporter: [['list']],
  use: {
    // The trailing slash matters: the tests open 'demo/' relative to it.
    baseURL: `${origin}/`,
    headless: true,
    // A failed or timed-out test keeps a screenshot beside its error-context.md (the page snapshot), so CI's artifact
    // shows which step the page was on; a passing test keeps nothing.
    screenshot: 'only-on-failure',
  },
  projects: [
    { name: 'chromium', use: { browserName: 'chromium', channel: process.env.CHROME_CHANNEL || undefined } },
    { name: 'firefox', use: { browserName: 'firefox' } },
    { name: 'webkit', use: { browserName: 'webkit' } },
  ],
  webServer: {
    command: 'node scripts/serve-site.mjs dist / 4173',
    url: `${origin}/demo/`,
    reuseExistingServer: false,
  },
})
