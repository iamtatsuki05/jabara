import { defineConfig } from '@playwright/test'

// The end-to-end test builds nothing itself: `npm run e2e` builds the site first. It needs the network, because the
// page downloads Pyodide from its CDN. Set CHROME_CHANNEL=chrome to use an installed Chrome instead of Playwright's.
// It serves dist at / or, with E2E_BASE=/jabara/, dist-base (built by `npm run build:base`) under that path and
// nowhere else, so a root-relative URL anywhere in the site fails the run. Both go through the same small server.
// Each browser is a project: `--project=chromium` (or firefox, webkit) runs one.
const base = process.env.E2E_BASE
const origin = 'http://127.0.0.1:4173'
export default defineConfig({
  testDir: 'e2e',
  timeout: 240_000,
  workers: 1,
  reporter: [['list']],
  use: {
    // The trailing slash matters: the tests open 'demo/' relative to it.
    baseURL: `${origin}${base ?? '/'}`,
    headless: true,
  },
  projects: [
    { name: 'chromium', use: { browserName: 'chromium', channel: process.env.CHROME_CHANNEL || undefined } },
    { name: 'firefox', use: { browserName: 'firefox' } },
    { name: 'webkit', use: { browserName: 'webkit' } },
  ],
  webServer: {
    command: `node scripts/serve-subpath.mjs ${base ? 'dist-base' : 'dist'} ${base ?? '/'} 4173`,
    url: `${origin}${base ?? '/'}demo/`,
    reuseExistingServer: false,
  },
})
