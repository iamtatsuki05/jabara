import { execFileSync } from 'node:child_process'
import { appendFileSync, mkdtempSync, readFileSync, rmSync, statSync, truncateSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import type { Page } from '@playwright/test'
import { expect, test } from './cdn-fixture'
import { tabKey } from './keyboard'
import { expectStill, watchShifts } from './shifts'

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

const DONE = 'Done. The result is below.'

/** Press the one button and wait for the run to end: the library loads itself first when it is not loaded yet. */
async function runDemo(page: Page): Promise<void> {
  await page.getByRole('button', { name: /Run the demo|Run again/ }).click()
  await expect(page.locator('#status')).toHaveText(DONE, { timeout: 150_000 })
}

async function openAdvanced(page: Page): Promise<void> {
  const advanced = page.locator('#advanced')
  if ((await advanced.getAttribute('open')) === null) await page.getByText('Other checkpoints, other codecs, or your own file or codec').click()
  await expect(page.locator('#file')).toBeEnabled()
}

async function chooseOwnFile(page: Page): Promise<void> {
  await page.goto('demo/')
  await openAdvanced(page)
  await page.getByLabel(/Your own file/).check()
}

const reportRows = async (page: Page) => JSON.parse((await page.locator('#results').getAttribute('data-report'))!) as Row[]

test('one press runs the bundled checkpoint, and the browser matches the host library byte for byte', async ({ page }) => {
  const requested: string[] = []
  page.on('request', (r) => requested.push(r.url()))
  await page.goto('demo/')
  // Nothing is downloaded before the visitor asks, and the page says what will be.
  await expect(page.locator('#consent')).toContainText(/about \d+ MB the first time.*cdn\.jsdelivr\.net.*Nothing is uploaded/)
  expect(requested.some((u) => u.includes('pyodide') || u.endsWith('.whl') || u.endsWith('.jbr'))).toBe(false)

  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#steps li[data-status="active"]')).toHaveCount(1)
  await expect(page.locator('#status')).toHaveText(DONE, { timeout: 150_000 })
  await expect(page.locator('#steps li[data-status="done"]')).toHaveCount(5)

  // The default run compares every codec the browser can run, delta and lossy ones included.
  const rows = await reportRows(page)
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
  // The chart shows, for each codec, the whole-checkpoint share the host library computes, and the proof beside it.
  for (const candidate of new Set(expected.map((r) => r.candidate))) {
    const mine = expected.filter((r) => r.candidate === candidate)
    const share = `${((100 * mine.reduce((s, r) => s + r.stored_bytes, 0)) / mine.reduce((s, r) => s + r.raw_bytes, 0)).toFixed(1)}%`
    const bar = page.locator(`#chart li[data-candidate="${candidate}"]`)
    await expect(bar.locator('.bar-value strong'), `${candidate} share`).toHaveText(share)
    await expect(bar.locator('.chip')).toContainText(mine.every((r) => r.lossless) ? 'Bit-exact' : 'Values changed')
  }
  await expect(page.locator('#verdict-title')).toHaveText('All 5 lossless codecs gave back the original, bit for bit')
  await expect(page.locator('#parts')).toContainText('Weights')
  await expect(page.locator('#roles')).toContainText('bit-exact')
  await expect(page.locator('#roles')).toContainText('largest error')
  // Emscripten's constants (a load average of 0.1, one CPU) are not shown as facts about the device.
  // The block beside the result names this device as the browser reports it, and the runtime that ran.
  const device = page.locator('#device-list')
  await expect(device).toContainText('Processor modelnot available in a browser')
  await expect(device).toContainText('Threads1: Pyodide runs Python on one thread')
  await expect(device).not.toContainText(/known after the run|…/)
  await expect(page.getByRole('link', { name: /results page/ })).toHaveAttribute('href', '../results/')
  await expect(page.locator('#env')).toContainText('Browser (user agent)')
  // The work is not announced as a paper: no text the run puts on the page says one exists.
  await expect(page.locator('body')).not.toContainText(/\bpapers?\b/i)
  await expect(page.locator('#env')).not.toContainText(/load average|CPU count/i)
  // A time is shown only when it spans enough ticks of the browser's clock to mean something.
  await expect(page.locator('#env')).toContainText('Clock tick, measured before the run')
  await expect(page.locator('#roles')).not.toContainText(/best 0(\.0)? ms/)
  // The wheel installs without its dependencies, so nothing is asked of PyPI.
  expect(requested.filter((u) => /pypi\.org|pythonhosted/.test(u))).toEqual([])
})

test('the result moves nothing on the page when it arrives', async ({ page }) => {
  await watchShifts(page)
  await page.goto('demo/')
  await expect(page.getByRole('button', { name: 'Run the demo' })).toBeEnabled()
  await runDemo(page)
  await page.waitForTimeout(2000) // the bars grow and the badges appear
  await expectStill(page)
})

test('a file over the limit is refused before it is read', async ({ page }) => {
  await chooseOwnFile(page)
  const big = join(mkdtempSync(join(tmpdir(), 'jabara-e2e-')), 'big.safetensors')
  writeFileSync(big, '')
  truncateSync(big, 65 * 2 ** 20) // a sparse file: the page must refuse it by its size alone
  await page.locator('#file').setInputFiles(big)
  await expect(page.locator('#file-error')).toContainText('larger than the demo accepts')
})

test('a file with a tensor over the cap is refused from its header', async ({ page }) => {
  await chooseOwnFile(page)
  const header = Buffer.from(JSON.stringify({ embed: { dtype: 'F16', shape: [32_000, 256], data_offsets: [0, 16_384_000] } }))
  const length = Buffer.alloc(8)
  length.writeBigUInt64LE(BigInt(header.length))
  await page.locator('#file').setInputFiles({ name: 'embed.safetensors', mimeType: 'application/octet-stream', buffer: Buffer.concat([length, header]) })
  await expect(page.locator('#file-error')).toContainText('holds more values than the demo accepts')
})

test('a file that is not safetensors is named as such', async ({ page }) => {
  await chooseOwnFile(page)
  await page.locator('#file').setInputFiles({ name: 'notes.safetensors', mimeType: 'text/plain', buffer: Buffer.from('this is just some text') })
  await expect(page.locator('#file-error')).toContainText('not a safetensors file')
})

test('a dropped folder is named as unreadable', async ({ page, browserName }) => {
  test.skip(browserName !== 'chromium', 'only the DevTools protocol of Chromium can drop a folder; Firefox and WebKit have none')
  await chooseOwnFile(page)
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

test('a file dropped anywhere on the page is taken, not opened by the browser', async ({ page }) => {
  await page.goto('demo/')
  await expect(page.locator('#file')).toBeEnabled()
  const transfer = await page.evaluateHandle((bytes) => {
    const dt = new DataTransfer()
    dt.items.add(new File([new Uint8Array(bytes)], 'dropped.safetensors'))
    return dt
  }, [...safetensors(['w', 'state.0.exp_avg'])])
  await page.locator('h1').dispatchEvent('drop', { dataTransfer: transfer })
  await expect(page.locator('#advanced')).toHaveAttribute('open', '')
  await expect(page.getByLabel(/Your own file/)).toBeChecked()
  await expect(page.locator('#file-hint')).toContainText('dropped.safetensors')
  expect(page.url()).toMatch(/\/demo\/$/)
})

test('pressing Run with no file chosen says so and starts nothing', async ({ page }) => {
  const requested: string[] = []
  page.on('request', (r) => requested.push(r.url()))
  await chooseOwnFile(page)
  await expect(page.locator('#consent')).toContainText('Choose a .safetensors file first')
  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#problem-title')).toHaveText('No file is chosen yet.')
  await expect(page.locator('#file')).toBeFocused()
  expect(requested.some((u) => u.includes('pyodide'))).toBe(false)
})

test('pressing Run with no codec ticked says so', async ({ page }) => {
  await page.goto('demo/')
  await openAdvanced(page)
  const ticked = page.locator('#candidates input:checked')
  while ((await ticked.count()) > 0) await ticked.first().uncheck()
  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#problem-title')).toHaveText('No codec is ticked.')
})

test('a second press while the library loads is answered, not ignored', async ({ page }) => {
  await page.goto('demo/')
  const run = page.getByRole('button', { name: 'Run the demo' })
  await run.click()
  await expect(page.getByRole('button', { name: 'Running…' })).toHaveAttribute('aria-disabled', 'true')
  // Playwright waits for an aria-disabled button to become enabled; a visitor's click reaches it at once.
  await page.getByRole('button', { name: 'Running…' }).click({ force: true })
  await expect(page.locator('#status')).toHaveText('The library is still loading. The run starts by itself when it is ready.')
  await expect(page.locator('#status')).toHaveText(DONE, { timeout: 150_000 })
})

test('a click on Run while the page is still starting is not lost', async ({ page }) => {
  let release = () => {}
  const held = new Promise<void>((resolve) => (release = resolve))
  await page.route('**/presets/presets.json', async (route) => {
    await held
    await route.continue()
  })
  await page.route('**/cdn.jsdelivr.net/**', (route) => route.abort())
  await page.goto('demo/', { waitUntil: 'domcontentloaded' })
  const run = page.getByRole('button', { name: 'Run the demo' })
  await expect(run).toBeDisabled()
  await expect(page.locator('#file')).toBeDisabled()
  release()
  await run.click()
  // The blocked download proves the click started a load.
  await expect(page.locator('#problem-title')).toContainText('Python runtime did not load')
})

test('blocking the runtime download shows a message and a way to retry', async ({ page }) => {
  await page.route('**/cdn.jsdelivr.net/**', (route) => route.abort())
  await page.goto('demo/')
  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#problem-title')).toContainText('Python runtime did not load')
  await expect(page.locator('#steps li[data-step="runtime"]')).toHaveAttribute('data-status', 'failed')
  await expect(page.getByRole('button', { name: 'Try again' })).toBeFocused()
})

test('a worker that cannot start is named, with what to do', async ({ page }) => {
  await page.route('**/assets/worker-*.js', (route) => route.fulfill({ status: 404, body: 'not found' }))
  await page.goto('demo/')
  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#problem-title')).toHaveText('The background worker that runs the library stopped.')
  await expect(page.getByRole('button', { name: 'Try again' })).toBeFocused()
})

test('a checkpoint that does not download is named, with what to do', async ({ page }) => {
  await page.route('**/presets/*.jbr', (route) => route.abort())
  await page.goto('demo/')
  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#problem-title')).toHaveText('The checkpoint could not be downloaded.', { timeout: 150_000 })
  await expect(page.locator('#steps li[data-step="read"]')).toHaveAttribute('data-status', 'failed')
})

test('a worker that dies after a result is reported at once, and the next press starts a new one', async ({ page }) => {
  await page.goto('demo/')
  await runDemo(page)
  // An exception the worker does not catch reaches the page as an `error` event, as the death of a worker does.
  await page.workers()[0].evaluate(() => setTimeout(() => {
    throw new Error('the worker died')
  }))
  await expect(page.locator('#problem-title')).toHaveText('The background worker that runs the library stopped.', { timeout: 5_000 })
  await page.getByRole('button', { name: 'Try again' }).click()
  await expect(page.locator('#status')).toHaveText(DONE, { timeout: 150_000 })
})

test('an offline device is told so before anything is downloaded', async ({ page, context }) => {
  await page.goto('demo/')
  await expect(page.getByRole('button', { name: 'Run the demo' })).toBeEnabled()
  await context.setOffline(true)
  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#problem-title')).toContainText('device is offline')
  await context.setOffline(false)
})

test('opened from a file, the page says how to open it and its links lead to the published site', async ({ page }) => {
  const dist = resolve(import.meta.dirname, '..', 'dist')
  await page.goto(pathToFileURL(join(dist, 'demo', 'index.html')).href)
  await expect(page.locator('#from-file')).toBeVisible()
  await expect(page.locator('#from-file')).toContainText('opened from a file, so the demo cannot run')
  await expect(page.locator('main')).toBeHidden()
  await expect(page.getByRole('link', { name: 'Docs', exact: true })).toHaveAttribute('href', 'https://jabara.iamtatsuki05.com/docs/')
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

test('a preset runs right after a file that could not be read', async ({ page, browserName }) => {
  // Chromium refuses to read a file that changed on disk after it was picked; Firefox and WebKit read the new bytes,
  // but no browser can read a picked file that is gone. Chromium tells a change by the modification time alone, so an
  // append in the same tick of the file system's clock as the write goes unnoticed: the time is moved on by hand.
  const spoil = (path: string) => {
    if (browserName !== 'chromium') return rmSync(path)
    const { mtime } = statSync(path)
    appendFileSync(path, Buffer.alloc(16))
    utimesSync(path, mtime, new Date(mtime.getTime() + 60_000))
  }
  await chooseOwnFile(page)
  const path = join(mkdtempSync(join(tmpdir(), 'jabara-e2e-')), 'changed.safetensors')
  writeFileSync(path, safetensors(['w']))
  await page.locator('#file').setInputFiles(path)
  await expect(page.locator('#file-hint')).toContainText('1 tensors')
  spoil(path)
  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#problem-title')).toContainText('could not read this file', { timeout: 150_000 })
  await page.getByRole('radio', { name: /Tiny GPT, step 100/ }).check()
  await runDemo(page)
  await expect(page.locator('#result-line')).toContainText('Tiny GPT, step 100')
  // A failed run after a result leaves no number of the old result on the page.
  const again = join(mkdtempSync(join(tmpdir(), 'jabara-e2e-')), 'again.safetensors')
  writeFileSync(again, safetensors(['w']))
  await page.getByLabel(/Your own file/).check()
  await page.locator('#file').setInputFiles(again)
  // By name: the first file stays chosen, and its hint also says 1 tensors.
  await expect(page.locator('#file-hint')).toContainText('again.safetensors, ')
  spoil(again)
  await page.getByRole('button', { name: 'Run again' }).click()
  await expect(page.locator('#problem-title')).toContainText('could not read this file')
  await expect(page.locator('#result-line')).toBeEmpty()
  await expect(page.locator('#roles')).toBeEmpty()
  await expect(page.locator('#results')).not.toHaveAttribute('data-report')
  await expect(page.locator('#verdict-title')).toHaveText('No result')
})

test('a chosen file stays chosen across a preset, and choosing the same file again takes it', async ({ page }) => {
  await chooseOwnFile(page)
  const path = join(mkdtempSync(join(tmpdir(), 'jabara-e2e-')), 'mine.safetensors')
  writeFileSync(path, safetensors(['w']))
  await page.locator('#file').setInputFiles(path)
  await expect(page.locator('#file-hint')).toContainText('mine.safetensors, ')
  await page.getByRole('radio', { name: /Tiny GPT, step 100/ }).check()
  await page.getByLabel(/Your own file/).check()
  await expect(page.locator('#file-hint')).toContainText('mine.safetensors, ')
  await expect(page.locator('#consent')).toContainText('Your file,')
  // The visitor fixes a refused file on disk and chooses it again, from the same path, in the file dialog.
  const choose = async () => {
    const chooser = page.waitForEvent('filechooser')
    await page.getByText('choose one').click()
    await (await chooser).setFiles(path)
  }
  writeFileSync(path, 'this is just some text')
  await choose()
  await expect(page.locator('#file-error')).toContainText('not a safetensors file')
  writeFileSync(path, safetensors(['w', 'state.0.exp_avg']))
  await choose()
  await expect(page.locator('#file-hint')).toContainText('2 tensors')
  // The input still shows the file the page took.
  expect(await page.locator('#file').evaluate((i: HTMLInputElement) => i.files?.[0]?.name)).toBe('mine.safetensors')
})

test('a dropped safetensors file runs with roles taken from its names', async ({ page }) => {
  await chooseOwnFile(page)
  const names = ['w', 'state.0.exp_avg', 'state.0.exp_avg_sq']
  await page.locator('#file').setInputFiles({ name: 'tiny.safetensors', mimeType: 'application/octet-stream', buffer: safetensors(names) })
  await expect(page.locator('#file-hint')).toContainText('3 tensors')
  // The delta codecs need an earlier checkpoint, which a file does not have.
  await expect(page.getByRole('checkbox', { name: /Subtract the earlier step/ })).toBeDisabled()
  await runDemo(page)
  const rows = await reportRows(page)
  expect([...new Set(rows.map((r) => r.role))].sort()).toEqual(['adam_m', 'adam_v', 'weight'])
  expect(rows.filter((r) => r.lossless).every((r) => r.bit_exact)).toBe(true)
  await expect(page.locator('#result-line')).toContainText('tiny.safetensors')
})

test('the limits do not present the rows of one run as independent timings', async ({ page }) => {
  await page.goto('demo/')
  const limits = page.locator('#limits')
  await expect(limits).toContainText('the rows of a run are not independent measurements')
  await expect(limits).toContainText('only with times from the same browser and device')
  await expect(limits).not.toContainText('compare them with each other')
})

test('a long file name does not widen the page', async ({ page }) => {
  const wide = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  await page.setViewportSize({ width: 320, height: 800 })
  await chooseOwnFile(page)
  expect(await wide()).toBe(0)
  const name = `${'checkpoint'.repeat(22)}.safetensors` // no hyphen or space to break at
  await page.locator('#file').setInputFiles({ name, mimeType: 'application/octet-stream', buffer: safetensors(['w']) })
  await expect(page.locator('#file-hint')).toContainText(name)
  expect(await wide()).toBe(0)
  await runDemo(page)
  await expect(page.locator('#result-line')).toContainText(name)
  expect(await wide()).toBe(0)
  await page.setViewportSize({ width: 1280, height: 800 })
  expect(await wide()).toBe(0)
})

test('keyboard focus stays on the button and the end of a run is announced', async ({ page, browserName }) => {
  const focused = () => page.evaluate(() => document.activeElement?.id || document.activeElement?.tagName)
  await page.goto('demo/')
  await page.getByRole('button', { name: 'Run the demo' }).focus()
  await page.keyboard.press('Enter')
  expect(await focused()).toBe('run')
  await expect(page.locator('#status')).toHaveText(DONE, { timeout: 150_000 })
  await expect(page.getByRole('heading', { name: 'Result' })).toBeFocused()
  await expect(page.getByRole('status').filter({ hasText: 'Done.' })).toHaveText(DONE)
  // Every bar's track is reachable by keyboard and names its parts.
  await page.keyboard.press(tabKey(browserName))
  await page.keyboard.press(tabKey(browserName))
  await expect(page.locator('#chart .bar-track').first()).toBeFocused()
  await expect(page.locator('#chart .bar-track').first()).toHaveAttribute('aria-label', /Weights .* of .*KiB|MiB/)
  await expect(page.locator('#tooltip')).toBeVisible()
})

/** Untick every built-in codec but `keep`, so that a run of the visitor's code stays short. */
async function onlyBuiltIn(page: Page, keep: string[]): Promise<void> {
  // By value: a locator of the ticked boxes changes under the loop as each is unticked.
  const ticked = await page.locator('#candidates input:checked').evaluateAll((boxes) => boxes.map((b) => (b as HTMLInputElement).value))
  for (const id of ticked) if (!keep.includes(id)) await page.locator(`#candidates input[value="${id}"]`).uncheck()
}

/** Put `code` in the editor, as typing it would. */
async function writeCode(page: Page, code: string): Promise<void> {
  await page.locator('#code').fill(code)
}

const codec = (id: string, body: string, head = '') => `${head}from jabara.codecs import Codec, register_codec


@register_codec
class Mine(Codec):
    id = "${id}"
    lossless = True

${body}
`

test("the example codec runs beside the built-in ones, and its row is bit-exact", async ({ page }) => {
  await page.goto('demo/')
  await openAdvanced(page)
  await expect(page.locator('#code')).toHaveValue(/class ByteGroupLzma\(Codec\):/)
  await expect(page.locator('#code-lines')).toHaveText(/^\d+ lines$/)
  await onlyBuiltIn(page, ['zstd/1', 'bytegroup-zstd/1'])
  await page.getByRole('button', { name: 'Run with my codec' }).click()
  await expect(page.locator('#status')).toHaveText(DONE, { timeout: 150_000 })
  const rows = await reportRows(page)
  expect([...new Set(rows.map((r) => r.candidate))]).toEqual(['zstd/1', 'bytegroup-zstd/1', 'bytegroup-lzma/1'])
  const mine = rows.filter((r) => r.candidate === 'bytegroup-lzma/1')
  expect(mine.map((r) => r.role).sort()).toEqual(['adam_m', 'adam_v', 'step', 'weight'])
  expect(mine.every((r) => r.lossless && r.bit_exact)).toBe(true)
  const row = page.locator('#chart li[data-candidate="bytegroup-lzma/1"]')
  await expect(row.locator('.bar-name')).toHaveText('bytegroup-lzma/1your code')
  await expect(row.locator('.chip')).toHaveText('Bit-exact')
  await expect(page.locator('#verdict-title')).toHaveText('All 3 lossless codecs gave back the original, bit for bit')
})

test('a lossless codec that does not give back its input is shown as failed, with the role and the tensor', async ({ page }) => {
  await page.goto('demo/')
  await openAdvanced(page)
  // The module imports every module the page lists, so the run also proves they import in the worker.
  const imports = await page.locator('#code-modules code').allTextContents()
  expect(imports).toEqual(['numpy', 'zlib', 'bz2', 'lzma', 'struct', 'zstandard'])
  await writeCode(
    page,
    codec(
      'zeros/1',
      '    def encode(self, data, meta, ref=None):\n        return bytes(data)\n\n    def decode(self, payload, meta, raw_length, ref=None):\n        return bytes(raw_length)',
      imports.map((m) => `import ${m}\n`).join('') + '\n',
    ),
  )
  await onlyBuiltIn(page, ['raw/1'])
  await page.getByRole('button', { name: 'Run with my codec' }).click()
  await expect(page.locator('#status')).toHaveText(DONE, { timeout: 150_000 })
  const mine = (await reportRows(page)).filter((r) => r.candidate === 'zeros/1')
  expect(mine.length).toBe(4)
  expect(mine.every((r) => r.lossless && !r.bit_exact)).toBe(true)
  const chip = page.locator('#chart li[data-candidate="zeros/1"] .chip')
  await expect(chip).toContainText('Decode failed')
  await expect(chip).toContainText(/weights, tensor \S+ chunk 0: checksum mismatch/)
  await expect(page.locator('#verdict-title')).toHaveText('1 codec did not give back the original')
})

test('a syntax error names its line, beside the code, and the runtime stays ready', async ({ page }) => {
  await page.goto('demo/')
  await openAdvanced(page)
  await writeCode(page, 'import zlib\n\ndef encode(data:\n    return zlib.compress(data)\n')
  await onlyBuiltIn(page, ['raw/1'])
  await page.getByRole('button', { name: 'Run with my codec' }).click()
  await expect(page.locator('#problem-title')).toHaveText('Python could not read your code.', { timeout: 150_000 })
  await expect(page.locator('#problem-detail')).toHaveText(/^my_codec\.py, line 3: SyntaxError: /)
  await expect(page.locator('#code-error pre')).toContainText('File "my_codec.py", line 3')
  await expect(page.locator('#code-gutter .bad')).toHaveText('3')
  await expect(page.locator('#steps li[data-step="compare"]')).toHaveAttribute('data-status', 'failed')
  // The code is still there to fix, and the built-in codecs run at once, with nothing to load again.
  await expect(page.locator('#code')).toHaveValue(/def encode\(data:/)
  await page.locator('#code-on').uncheck()
  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#status')).toHaveText(DONE, { timeout: 30_000 })
  await expect(page.locator('#code-error')).toBeHidden()
})

test('a codec that never ends is stopped at the time limit, the runtime starts again, and the built-in codecs still run', async ({ page }) => {
  test.setTimeout(300_000)
  await page.goto('demo/')
  await openAdvanced(page)
  const limit = Number((await page.locator('#code-part .code-on small').textContent())!.match(/longer than (\d+)\ss/)![1])
  await writeCode(page, codec('forever/1', '    def encode(self, data, meta, ref=None):\n        while True:\n            pass\n\n    def decode(self, payload, meta, raw_length, ref=None):\n        return payload'))
  await onlyBuiltIn(page, ['raw/1'])
  await page.getByRole('button', { name: 'Run with my codec' }).click()
  await expect(page.locator('#status')).toHaveText(/Comparing codecs: 2 of 2, forever\/1/, { timeout: 150_000 })
  await expect(page.locator('#problem-title')).toHaveText(`Your code ran for more than ${limit} s, so the page stopped it.`, { timeout: (limit + 15) * 1000 })
  await expect(page.getByRole('button', { name: 'Starting again…' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Run the demo' })).toBeVisible({ timeout: 60_000 })
  await expect(page.locator('#problem-title')).toHaveText(`Your code ran for more than ${limit} s, so the page stopped it.`)
  await page.locator('#code-on').uncheck()
  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#status')).toHaveText(DONE, { timeout: 60_000 })
  expect((await reportRows(page)).map((r) => r.candidate)).not.toContain('forever/1')
})

test('a reload keeps the code in the editor and runs nothing', async ({ page }) => {
  const requested: string[] = []
  page.on('request', (r) => requested.push(r.url()))
  await page.goto('demo/')
  await openAdvanced(page)
  await writeCode(page, '# my codec, kept across a reload\n')
  await page.locator('#code-on').check()
  await page.reload()
  await openAdvanced(page)
  await expect(page.locator('#code')).toHaveValue('# my codec, kept across a reload\n')
  await expect(page.locator('#code-on')).not.toBeChecked()
  await expect(page.locator('#status')).toHaveText('')
  expect(page.workers()).toHaveLength(0)
  expect(requested.some((u) => u.includes('pyodide'))).toBe(false)
  // "Load the example" puts it back.
  await page.getByRole('button', { name: 'Load the example' }).click()
  await expect(page.locator('#code')).toHaveValue(/class ByteGroupLzma\(Codec\):/)
})

test('the code saves as my_codec.py, as it is in the editor', async ({ page }) => {
  await page.goto('demo/')
  await openAdvanced(page)
  await writeCode(page, '# saved\n')
  const saved = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Download as a .py file' }).click()
  const file = await saved
  expect(file.suggestedFilename()).toBe('my_codec.py')
  expect(readFileSync(await file.path(), 'utf8')).toBe('# saved\n')
})
