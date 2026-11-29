import { execFileSync } from 'node:child_process'
import { appendFileSync, mkdtempSync, truncateSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

interface Row {
  candidate: string
  role: string
  stored_bytes: number
  raw_bytes: number
  lossless: boolean
  bit_exact: boolean
  max_abs_err: number | null
}

const ROOT = resolve(import.meta.dirname, '..', '..')
const expected = JSON.parse(
  execFileSync('uv', ['run', '--no-sync', 'python', 'web/scripts/demo_expected.py'], { cwd: ROOT, encoding: 'utf8', maxBuffer: 2 ** 26 }),
) as Row[]

async function loadLibrary(page: Page): Promise<void> {
  await page.goto('/demo/')
  await page.getByRole('button', { name: 'Load the library' }).click()
  await expect(page.locator('#load-status')).toContainText('Ready.', { timeout: 150_000 })
}

test('a preset comparison in the browser matches the host library byte for byte', async ({ page }) => {
  const requested: string[] = []
  page.on('request', (r) => requested.push(r.url()))
  await page.goto('/demo/')
  // Nothing is downloaded before the visitor asks.
  expect(requested.some((u) => u.includes('pyodide') || u.endsWith('.whl'))).toBe(false)

  await page.getByRole('button', { name: 'Load the library' }).click()
  await expect(page.locator('#load-status')).toContainText('Ready.', { timeout: 150_000 })

  // The default input is the later preset; tick the two quantizers as well. The delta codecs are on by default.
  await page.getByRole('checkbox', { name: /quant8-linear/ }).check()
  await page.getByRole('checkbox', { name: /quant8-log/ }).check()
  await page.getByRole('button', { name: 'Run the comparison' }).click()
  await expect(page.locator('#outcome')).toBeVisible({ timeout: 150_000 })

  const rows = JSON.parse((await page.locator('#outcome').getAttribute('data-report'))!) as Row[]
  expect(rows.length).toBe(expected.length)
  for (const want of expected) {
    const got = rows.find((r) => r.candidate === want.candidate && r.role === want.role)
    expect(got, `${want.candidate} / ${want.role} is in the browser report`).toBeDefined()
    expect(got!.stored_bytes, `stored_bytes of ${want.candidate} / ${want.role}`).toBe(want.stored_bytes)
    expect(got!.raw_bytes).toBe(want.raw_bytes)
    expect(got!.lossless).toBe(want.lossless)
    if (want.lossless) expect(got!.bit_exact, `${want.candidate} / ${want.role} is bit-exact`).toBe(true)
    else if (want.role === 'weight') expect(got!.max_abs_err).toBeGreaterThan(0)
    else expect(got!.max_abs_err).not.toBeNull()
  }
  expect(rows.filter((r) => r.lossless).length).toBeGreaterThanOrEqual(12)
  await expect(page.locator('#roles')).toContainText('bit-exact')
  await expect(page.locator('#roles')).toContainText('max abs error')
  // Emscripten's constants (a load average of 0.1, one CPU) are not shown as facts about the device.
  await expect(page.locator('#env')).toContainText('Browser (user agent)')
  await expect(page.locator('#env')).not.toContainText(/load average|CPU count/i)
  // A time is shown only when it spans enough ticks of the browser's clock to mean something.
  await expect(page.locator('#env')).toContainText('Clock tick, measured before the run')
  await expect(page.locator('#roles')).not.toContainText(/best 0(\.0)? ms/)
  // The wheel installs without its dependencies, so nothing is asked of PyPI.
  expect(requested.filter((u) => /pypi\.org|pythonhosted/.test(u))).toEqual([])
})

test('a file over the limit is refused before it is read', async ({ page }) => {
  await page.goto('/demo/')
  await page.getByLabel('Your own file').check()
  const big = join(mkdtempSync(join(tmpdir(), 'jabara-e2e-')), 'big.safetensors')
  writeFileSync(big, '')
  truncateSync(big, 65 * 2 ** 20) // a sparse file: the page must refuse it by its size alone
  await page.locator('#file').setInputFiles(big)
  await expect(page.locator('#file-error')).toContainText('larger than the demo accepts')
})

test('a file with a tensor over the cap is refused from its header', async ({ page }) => {
  await page.goto('/demo/')
  await page.getByLabel('Your own file').check()
  const header = Buffer.from(JSON.stringify({ embed: { dtype: 'F16', shape: [32_000, 256], data_offsets: [0, 16_384_000] } }))
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(header.length))
  await page.locator('#file').setInputFiles({ name: 'embed.safetensors', mimeType: 'application/octet-stream', buffer: Buffer.concat([length, header]) })
  await expect(page.locator('#file-error')).toContainText('holds more values than the demo accepts')
})

test('a file that is not safetensors is named as such', async ({ page }) => {
  await page.goto('/demo/')
  await page.getByLabel('Your own file').check()
  await page.locator('#file').setInputFiles({ name: 'notes.safetensors', mimeType: 'text/plain', buffer: Buffer.from('this is just some text') })
  await expect(page.locator('#file-error')).toContainText('not a safetensors file')
})

test('a dropped folder is named as unreadable', async ({ page }) => {
  await page.goto('/demo/')
  await page.getByLabel('Your own file').check()
  // Playwright cannot drop a folder; Chromium's DevTools protocol drops one as the operating system would.
  const folder = mkdtempSync(join(tmpdir(), 'jabara-e2e-folder-'))
  const cdp = await page.context().newCDPSession(page)
  // The protocol takes viewport coordinates, so the drop zone must be on screen.
  await page.locator('#drop').scrollIntoViewIfNeeded()
  const box = (await page.locator('#drop').boundingBox())!
  const data = { items: [], files: [folder], dragOperationsMask: 1 }
  for (const type of ['dragEnter', 'dragOver', 'drop'] as const) {
    await cdp.send('Input.dispatchDragEvent', { type, x: box.x + box.width / 2, y: box.y + box.height / 2, data })
  }
  await expect(page.locator('#file-error')).toContainText('could not read this file')
})

test('a click on Load while the page is still starting is not lost', async ({ page }) => {
  let release = () => {}
  const held = new Promise<void>((resolve) => (release = resolve))
  await page.route('**/presets/presets.json', async (route) => {
    await held
    await route.continue()
  })
  await page.route('**/cdn.jsdelivr.net/**', (route) => route.abort())
  await page.goto('/demo/', { waitUntil: 'domcontentloaded' })
  const load = page.getByRole('button', { name: 'Load the library' })
  await expect(load).toBeDisabled()
  await expect(page.locator('#file')).toBeDisabled()
  release()
  await load.click()
  // The blocked download proves the click started a load.
  await expect(page.locator('#problem-title')).toContainText('Python runtime did not load')
})

test('blocking the runtime download shows a message and a way to retry', async ({ page }) => {
  await page.route('**/cdn.jsdelivr.net/**', (route) => route.abort())
  await page.goto('/demo/')
  await page.getByRole('button', { name: 'Load the library' }).click()
  await expect(page.locator('#problem-title')).toContainText('Python runtime did not load')
  await expect(page.getByRole('button', { name: 'Try again' }).first()).toBeFocused()
})

/** A small float32 safetensors file whose tensors take the given names. */
function safetensors(names: string[]): Buffer {
  const data = Buffer.alloc(4096 * 4 * names.length)
  for (let i = 0; i < data.length / 4; i++) data.writeFloatLE(Math.sin(i) * 0.02, i * 4)
  const header = Buffer.from(
    JSON.stringify(Object.fromEntries(names.map((n, i) => [n, { dtype: 'F32', shape: [4096], data_offsets: [i * 16384, (i + 1) * 16384] }]))),
  )
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(header.length))
  return Buffer.concat([length, header, data])
}

test('a preset runs right after a file that could not be read', async ({ page }) => {
  await loadLibrary(page)
  await page.getByLabel('Your own file').check()
  const path = join(mkdtempSync(join(tmpdir(), 'jabara-e2e-')), 'changed.safetensors')
  writeFileSync(path, safetensors(['w']))
  await page.locator('#file').setInputFiles(path)
  await expect(page.locator('#file-hint')).toContainText('1 tensors')
  // Chromium refuses to read a file that changed on disk after it was picked.
  appendFileSync(path, Buffer.alloc(16))
  await page.getByRole('button', { name: 'Run the comparison' }).click()
  await expect(page.locator('#problem-title')).toContainText('could not read this file')
  await page.getByLabel('Tiny GPT, step 100').check()
  await page.getByRole('button', { name: 'Run the comparison' }).click()
  await expect(page.locator('#outcome')).toBeVisible({ timeout: 60_000 })
})

test('a dropped safetensors file runs with roles taken from its names', async ({ page }) => {
  await loadLibrary(page)
  await page.getByLabel('Your own file').check()
  const names = ['w', 'state.0.exp_avg', 'state.0.exp_avg_sq']
  await page.locator('#file').setInputFiles({ name: 'tiny.safetensors', mimeType: 'application/octet-stream', buffer: safetensors(names) })
  await expect(page.locator('#file-hint')).toContainText('3 tensors')
  await page.getByRole('button', { name: 'Run the comparison' }).click()
  await expect(page.locator('#outcome')).toBeVisible({ timeout: 60_000 })
  const rows = JSON.parse((await page.locator('#outcome').getAttribute('data-report'))!) as Row[]
  expect([...new Set(rows.map((r) => r.role))].sort()).toEqual(['adam_m', 'adam_v', 'weight'])
  expect(rows.filter((r) => r.lossless).every((r) => r.bit_exact)).toBe(true)
})

test('the limits do not present the rows of one run as independent timings', async ({ page }) => {
  await page.goto('/demo/')
  const limits = page.locator('#limits')
  await expect(limits).toContainText('the rows of a run are not independent measurements')
  await expect(limits).toContainText('only with times from the same browser and device')
  await expect(limits).not.toContainText('compare them with each other')
})

test('a long file name does not widen the page', async ({ page }) => {
  const wide = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  await page.setViewportSize({ width: 360, height: 800 })
  await loadLibrary(page)
  expect(await wide()).toBe(0)
  await page.getByLabel('Your own file').check()
  const name = `${'checkpoint'.repeat(22)}.safetensors` // no hyphen or space to break at
  await page.locator('#file').setInputFiles({ name, mimeType: 'application/octet-stream', buffer: safetensors(['w']) })
  await expect(page.locator('#file-hint')).toContainText(name)
  expect(await wide()).toBe(0)
  await page.getByRole('button', { name: 'Run the comparison' }).click()
  await expect(page.locator('#outcome-summary')).toContainText(name, { timeout: 60_000 })
  expect(await wide()).toBe(0)
  await page.setViewportSize({ width: 1280, height: 800 })
  expect(await wide()).toBe(0)
})

test('keyboard focus stays on the controls and the end of a run is announced', async ({ page }) => {
  const focused = () => page.evaluate(() => document.activeElement?.id || document.activeElement?.tagName)
  await page.goto('/demo/')
  await page.getByRole('button', { name: 'Load the library' }).focus()
  await page.keyboard.press('Enter')
  expect(await focused()).toBe('load')
  await expect(page.locator('#load-status')).toContainText('Ready.', { timeout: 150_000 })
  await expect(page.getByLabel('Tiny GPT, step 100')).toBeFocused()
  await page.getByRole('button', { name: 'Run the comparison' }).focus()
  await page.keyboard.press('Enter')
  expect(await focused()).toBe('run')
  await expect(page.locator('#outcome')).toBeVisible({ timeout: 60_000 })
  await expect(page.getByRole('heading', { name: 'Results' })).toBeFocused()
  await expect(page.getByRole('status').filter({ hasText: 'Done.' })).toHaveText('Done. The results are below.')
})
