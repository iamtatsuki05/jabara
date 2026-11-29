import { defineConfig } from '@playwright/test'

// The end-to-end test builds nothing itself: `npm run e2e` builds the site first. It needs the network, because the
// page downloads Pyodide from its CDN. Set CHROME_CHANNEL=chrome to use an installed Chrome instead of Playwright's.
// With E2E_BASE=/jabara/ it serves dist-base (built by `npm run build:base`) under that path and nowhere else, so a
// root-relative URL anywhere in the site fails the run.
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
    channel: process.env.CHROME_CHANNEL || undefined,
    headless: true,
  },
  webServer: {
    command: base ? `node scripts/serve-subpath.mjs dist-base ${base} 4173` : 'npx vite preview --host 127.0.0.1 --port 4173 --strictPort',
    url: `${origin}${base ?? '/'}demo/`,
    reuseExistingServer: false,
  },
})
