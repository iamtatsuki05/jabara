// Render the PNG icons and the social image from public/favicon.svg and the site's fonts, with Playwright's Chromium.
// The outputs are committed; run this again after changing the mark or the social card.
// Usage: node scripts/make-icons.mjs
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { chromium } from '@playwright/test'

const PUBLIC = resolve(dirname(fileURLToPath(import.meta.url)), '..', 'public')
// The PNGs repeat the shape drawn in `mark` below; stop if the SVG has changed shape since.
if (!readFileSync(join(PUBLIC, 'favicon.svg'), 'utf8').includes('M8 7l4 4 4-4 4 4 4-4M8 25l4-4 4 4 4-4 4 4M12 11v10M20 11v10')) {
  throw new Error('public/favicon.svg no longer matches the mark this script draws')
}
const font = (file) => pathToFileURL(join(PUBLIC, 'fonts', file)).href
const gothic = (weight) =>
  pathToFileURL(join(PUBLIC, '..', 'node_modules', '@fontsource', 'biz-udpgothic', 'files', `biz-udpgothic-latin-${weight}-normal.woff2`)).href

// The light colours of the mark; a PNG cannot follow the visitor's colour scheme.
const TILE = '#cb3000'
const FOLD = '#fefdfa'
const PAPER = '#f9f5ec'
const INK = '#0e1838'
const MUTED = '#545d75'
const ROLES = ['#3567b0', '#c07a12', '#0a9479', '#6f54b8']

/** The mark alone, the folds drawn at `scale` of the tile so that a maskable icon keeps them inside its safe zone. */
const mark = (scale) => `
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="100%" height="100%">
    <rect width="32" height="32" fill="${TILE}" />
    <g transform="translate(16 16) scale(${scale}) translate(-16 -16)">
      <path d="M4 10l4-4v20l-4-4zM28 10l-4-4v20l4-4z" fill="${FOLD}" />
      <path d="M8 7l4 4 4-4 4 4 4-4M8 25l4-4 4 4 4-4 4 4M12 11v10M20 11v10" fill="none" stroke="${FOLD}" stroke-width="2.4" stroke-linejoin="miter" />
    </g>
  </svg>`

const card = `
  <style>
    @font-face { font-family: Gothic; src: url(${gothic(400)}); font-weight: 400; }
    @font-face { font-family: Gothic; src: url(${gothic(700)}); font-weight: 700; }
    @font-face { font-family: Mono; src: url(${font('jetbrains-mono.woff2')}); font-weight: 100 800; }
    html, body { margin: 0; }
    body { width: 1200px; height: 630px; box-sizing: border-box; padding: 64px 72px 56px; background: ${PAPER}; color: ${INK};
           font-family: Gothic; display: flex; flex-direction: column; }
    .brand { display: flex; align-items: center; gap: 20px; font: 700 44px/1 Gothic; letter-spacing: -0.02em; }
    .brand .m { width: 64px; height: 64px; }
    h1 { margin: 56px 0 0; max-width: 15ch; font: 700 66px/1.04 Gothic; letter-spacing: -0.03em; }
    .foot { margin-top: auto; padding-top: 22px; border-top: 2px solid ${INK}; display: flex; align-items: center; gap: 40px; }
    .parts { display: flex; gap: 3px; width: 520px; height: 26px; }
    .parts span { flex: 1; }
    .parts span:last-child { flex: 0 0 6px; }
    .url { margin-left: auto; font: 500 24px/1 Mono; color: ${MUTED}; }
  </style>
  <div class="brand"><div class="m">${mark(1)}</div>Jabara</div>
  <h1>Compress training checkpoints behind one codec interface</h1>
  <div class="foot">
    <div class="parts">${ROLES.map((c) => `<span style="background:${c}"></span>`).join('')}</div>
    <div class="url">iamtatsuki05.github.io/jabara</div>
  </div>`

const tmp = mkdtempSync(join(tmpdir(), 'jabara-icons-'))
const browser = await chromium.launch()
try {
  const page = await browser.newPage({ colorScheme: 'light' })
  const icons = [
    ['favicon-32.png', 32, mark(1)],
    ['apple-touch-icon.png', 180, mark(1)],
    ['icon-192.png', 192, mark(1)],
    ['icon-512.png', 512, mark(1)],
    ['icon-maskable-512.png', 512, mark(0.72)],
  ]
  for (const [file, size, body] of icons) {
    await page.setViewportSize({ width: size, height: size })
    await page.setContent(`<style>html,body{margin:0}</style><div style="width:${size}px;height:${size}px">${body}</div>`)
    await page.screenshot({ path: join(PUBLIC, file), omitBackground: false })
    console.log(`${file} ${size}x${size}`)
  }
  // A page from a file may load the fonts from files; a page set from a string may not.
  const html = join(tmp, 'og.html')
  writeFileSync(html, `<!doctype html><meta charset="utf-8">${card}`)
  await page.setViewportSize({ width: 1200, height: 630 })
  await page.goto(pathToFileURL(html).href)
  await page.evaluate(() => document.fonts.ready)
  await page.screenshot({ path: join(PUBLIC, 'og.png') })
  console.log('og.png 1200x630')
} finally {
  await browser.close()
  rmSync(tmp, { recursive: true, force: true })
}
