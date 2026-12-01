import { describe, expect, it } from 'vitest'
import { CANDIDATES, CODE_SECONDS, DOWNLOAD_MB, MAX_FILE_BYTES, MAX_TENSOR_VALUES, PYODIDE_VERSION } from '../src/demo/config'
import { browserName, deviceRows, operatingSystem } from '../src/demo/device'
import { classify, codeSummary, isCodeError, isFatal, messageFor, restartsRuntime, type ErrorCode } from '../src/demo/errors'
import { baseOf, consentText, environmentRows, type Manifest } from '../src/demo/page'
import { roleFor, rolesFor } from '../src/demo/roles'
import { checkSize, inspect, isError, readHeader } from '../src/demo/safetensors'
import { initial, progress, step, STEPS, type Effect, type Event, type Outcome, type State } from '../src/demo/state'
import { environment } from './fixtures'

function safetensors(header: unknown, size?: number): { bytes: Uint8Array; size: number } {
  const json = new TextEncoder().encode(JSON.stringify(header))
  const bytes = new Uint8Array(8 + json.length)
  new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true)
  bytes.set(json, 8)
  return { bytes, size: size ?? bytes.length }
}

describe('role rule', () => {
  it('uses the OptimizerSchema table on the last part of the name', () => {
    expect(roleFor('state.0.exp_avg')).toBe('adam_m')
    expect(roleFor('optimizer/state/3/exp_avg_sq')).toBe('adam_v')
    expect(roleFor('state/0/max_exp_avg_sq')).toBe('adam_vmax')
    expect(roleFor('state.0.momentum_buffer')).toBe('momentum')
    expect(roleFor('state.0.step')).toBe('step')
  })
  it('makes every other tensor a weight', () => {
    expect(roleFor('model.layers.0.attn.weight')).toBe('weight')
    expect(roleFor('exp_avg.weight')).toBe('weight')
    expect(roleFor('')).toBe('weight')
  })
  it('does not read names off the prototype chain', () => {
    for (const name of ['constructor', 'a.toString', 'a/__proto__', 'hasOwnProperty']) expect(roleFor(name)).toBe('weight')
  })
  it('maps every name', () => {
    expect(rolesFor(['w', 's.exp_avg'])).toEqual({ w: 'weight', 's.exp_avg': 'adam_m' })
  })
})

describe('size limit', () => {
  it('refuses a file over the limit from its size alone and accepts one at the limit', () => {
    expect(checkSize(MAX_FILE_BYTES)).toBeNull()
    expect(checkSize(MAX_FILE_BYTES + 1)?.code).toBe('file-too-large')
  })
  it('does not read an oversized file', async () => {
    let reads = 0
    const file = { name: 'big.safetensors', size: MAX_FILE_BYTES + 1, slice: () => (reads++, new Blob([])) }
    const result = await inspect(file as unknown as Blob & { name: string })
    expect(isError(result) && result.code).toBe('file-too-large')
    expect(reads).toBe(0)
  })
})

describe('safetensors header', () => {
  it('lists tensor names and skips __metadata__', () => {
    const { bytes, size } = safetensors({ __metadata__: { a: 'b' }, w: {}, 'x.exp_avg': {} })
    expect(readHeader(bytes, size)).toEqual([
      { name: 'w', values: 0 },
      { name: 'x.exp_avg', values: 0 },
    ])
  })
  it('counts the values of each tensor from its shape', () => {
    const { bytes, size } = safetensors({ w: { shape: [3, 4] }, s: { shape: [] } })
    expect(readHeader(bytes, size)).toEqual([
      { name: 'w', values: 12 },
      { name: 's', values: 1 },
    ])
  })
  it('refuses a file with a tensor over the limit from its header alone and accepts one at the limit', async () => {
    const file = (values: number) => {
      const { bytes } = safetensors({ small: { dtype: 'F32', shape: [2] }, big: { dtype: 'U8', shape: [values] } })
      return Object.assign(new Blob([new Uint8Array(bytes)]), { name: 'big.safetensors' })
    }
    const over = await inspect(file(MAX_TENSOR_VALUES + 1))
    expect(isError(over) && over.code).toBe('tensor-too-large')
    expect(isError(await inspect(file(MAX_TENSOR_VALUES)))).toBe(false)
  })
  it.each([
    ['too short', new Uint8Array(3), 3],
    ['a length past the file', new Uint8Array([255, 255, 255, 255, 0, 0, 0, 0, 1]), 9],
    ['text', new TextEncoder().encode('just some text, not a checkpoint'), 32],
  ])('rejects %s', (_, bytes, size) => {
    const result = readHeader(bytes, size)
    expect(Array.isArray(result)).toBe(false)
    expect((result as { code: string }).code).toBe('not-safetensors')
  })
  it('rejects a header that is JSON but not an object', () => {
    const { bytes, size } = safetensors([1, 2])
    expect((readHeader(bytes, size) as { code: string }).code).toBe('not-safetensors')
  })
  it('inspects a whole file and assigns roles', async () => {
    const { bytes } = safetensors({ w: {}, 's.step': {} })
    const picked = await inspect(Object.assign(new Blob([new Uint8Array(bytes)]), { name: 'a.safetensors' }))
    expect(picked).toEqual({ name: 'a.safetensors', size: bytes.length, roles: { w: 'weight', 's.step': 'step' } })
  })
  it('names a file the browser cannot read, such as a dropped folder, instead of throwing', async () => {
    const unreadable = new DOMException('A requested file or directory could not be found', 'NotFoundError')
    const folder = { name: 'checkpoints', size: 4096, slice: () => ({ arrayBuffer: () => Promise.reject(unreadable) }) }
    const result = await inspect(folder as unknown as Blob & { name: string })
    expect(isError(result) && result.code).toBe('unreadable-file')
  })
})

const outcome = { report: { bench: 1, environment, rows: [] }, stats: { heapBytes: 1, rawBytes: 1, seconds: 1, timerResolution: 0.001 }, label: 'x' } as Outcome
/** Feed `events` from `state` and collect the effects, as the page does. */
function run(state: State, ...events: Event[]): { state: State; effects: Effect[] } {
  const effects: Effect[] = []
  for (const event of events) {
    const next = step(state, event)
    state = next.state
    effects.push(next.effect)
  }
  return { state, effects }
}

describe('state machine', () => {
  const ready = run(initial, { type: 'press' }, { type: 'stage', stage: 'packages' }, { type: 'ready' }, { type: 'result', outcome }).state
  it('loads the library on the first press and starts the run as soon as it is ready, with no second press', () => {
    const { state, effects } = run(initial, { type: 'press' }, { type: 'stage', stage: 'library' }, { type: 'ready' })
    expect(effects).toEqual(['load', null, 'run'])
    expect(state).toEqual({ kind: 'running', done: 0, total: 0, codec: '', defining: false })
  })
  it('goes through running to a result, and a later press runs again without loading', () => {
    expect(ready).toEqual({ kind: 'ready', last: { kind: 'outcome', outcome } })
    const again = run(ready, { type: 'press' }, { type: 'progress', done: 1, total: 2, codec: 'zstd/1' })
    expect(again.effects).toEqual(['run', null])
    expect(again.state).toMatchObject({ kind: 'running', done: 1, total: 2, codec: 'zstd/1' })
  })
  it('answers a press during a load or a run with busy, and changes nothing', () => {
    const loading = run(initial, { type: 'press' }).state
    expect(step(loading, { type: 'press' })).toEqual({ state: loading, effect: 'busy' })
    const running = run(ready, { type: 'press' }).state
    expect(step(running, { type: 'press' })).toEqual({ state: running, effect: 'busy' })
  })
  it('ignores a late message', () => {
    expect(step(ready, { type: 'result', outcome }).state).toBe(ready)
    expect(step(initial, { type: 'ready' }).state).toBe(initial)
  })
  it('breaks on a fatal error during loading, at the step it was on, and loads again on the next press', () => {
    const broken = run(initial, { type: 'press' }, { type: 'stage', stage: 'packages' }, { type: 'error', error: { code: 'runtime-load', detail: '' } }).state
    expect(broken).toMatchObject({ kind: 'broken', at: 'packages' })
    expect(run(broken, { type: 'press' })).toMatchObject({ state: { kind: 'loading' }, effects: ['load'] })
  })
  it('keeps the runtime ready after a file error, and the next press runs without loading', () => {
    const failed = run(ready, { type: 'press' }, { type: 'error', error: { code: 'not-safetensors', detail: 'x' } }).state
    expect(failed).toMatchObject({ kind: 'ready', last: { kind: 'error', error: { code: 'not-safetensors' }, at: 'read' } })
    expect(run(failed, { type: 'press' })).toMatchObject({ state: { kind: 'running' }, effects: ['run'] })
  })
  it('breaks on out of memory or a dead worker during a run', () => {
    for (const code of ['out-of-memory', 'worker-failed'] as const) {
      const at = run(ready, { type: 'press' }, { type: 'progress', done: 0, total: 3, codec: 'zstd/1' }, { type: 'error', error: { code, detail: '' } }).state
      expect(at).toMatchObject({ kind: 'broken', at: 'compare' })
    }
  })
  it('breaks on a dead worker after a run, and loads again on the next press', () => {
    const broken = run(ready, { type: 'error', error: { code: 'worker-failed', detail: '' } }).state
    expect(broken).toMatchObject({ kind: 'broken', error: { code: 'worker-failed' } })
    expect(run(broken, { type: 'press' })).toMatchObject({ state: { kind: 'loading' }, effects: ['load'] })
  })
  it("runs the visitor's code after the read, then compares its codecs like the others", () => {
    const defining = run(ready, { type: 'press' }, { type: 'defining' }).state
    expect(defining).toEqual({ kind: 'running', done: 0, total: 0, codec: '', defining: true })
    expect(step(defining, { type: 'progress', done: 7, total: 8, codec: 'mine/1' }).state).toEqual({ kind: 'running', done: 7, total: 8, codec: 'mine/1', defining: false })
    // Between the codecs and the first progress the worker may download the earlier checkpoint: a step of the read again.
    const defined = step(defining, { type: 'defined' }).state
    expect(defined).toEqual({ kind: 'running', done: 0, total: 0, codec: '', defining: false })
    expect(step(defined, { type: 'error', error: { code: 'checkpoint-download', detail: '' } }).state).toMatchObject({ last: { at: 'read' } })
  })
  it("keeps the runtime ready after an error of the visitor's code, failed at the compare step, and runs again on a press", () => {
    for (const events of [[{ type: 'defining' }], [{ type: 'progress', done: 7, total: 8, codec: 'mine/1' }]] as Event[][]) {
      const failed = run(ready, { type: 'press' }, ...events, { type: 'error', error: { code: 'codec-raised', detail: 'x', line: 3 } })
      expect(failed.state).toMatchObject({ kind: 'ready', last: { kind: 'error', error: { code: 'codec-raised', line: 3 }, at: 'compare' } })
      expect(failed.effects.at(-1)).toBeNull()
      expect(run(failed.state, { type: 'press' })).toMatchObject({ state: { kind: 'running' }, effects: ['run'] })
    }
  })
  it('starts the runtime again after the time limit and ends in the timeout, running nothing by itself', () => {
    const timeout = { code: 'codec-timeout', detail: '' } as const
    const stopped = run(ready, { type: 'press' }, { type: 'progress', done: 7, total: 8, codec: 'mine/1' }, { type: 'error', error: timeout })
    expect(stopped.state).toEqual({ kind: 'loading', stage: 'runtime', after: { kind: 'error', error: timeout, at: 'compare' } })
    expect(stopped.effects.at(-1)).toBe('load')
    // A press while it starts again is answered and changes nothing.
    expect(step(stopped.state, { type: 'press' })).toEqual({ state: stopped.state, effect: 'busy' })
    const back = run(stopped.state, { type: 'stage', stage: 'library' }, { type: 'ready' })
    expect(back.state).toEqual({ kind: 'ready', last: { kind: 'error', error: timeout, at: 'compare' } })
    expect(back.effects).toEqual([null, null])
    expect(run(back.state, { type: 'press' }).effects).toEqual(['run'])
  })
  it('breaks when the runtime cannot start again after the time limit', () => {
    const stopped = run(ready, { type: 'press' }, { type: 'defining' }, { type: 'error', error: { code: 'codec-timeout', detail: '' } }).state
    expect(step(stopped, { type: 'error', error: { code: 'runtime-load', detail: '' } }).state).toMatchObject({ kind: 'broken', at: 'runtime' })
  })
})

describe('progress list', () => {
  const statuses = (s: State) => STEPS.map((x) => progress(s)[x])
  it('shows every step pending before the first press', () => {
    expect(statuses(initial)).toEqual(['pending', 'pending', 'pending', 'pending', 'pending'])
  })
  it('marks the steps before the current one done', () => {
    expect(statuses({ kind: 'loading', stage: 'library', after: null })).toEqual(['done', 'done', 'active', 'pending', 'pending'])
    expect(statuses({ kind: 'running', done: 0, total: 0, codec: '', defining: false })).toEqual(['done', 'done', 'done', 'active', 'pending'])
    expect(statuses({ kind: 'running', done: 0, total: 0, codec: '', defining: true })).toEqual(['done', 'done', 'done', 'done', 'active'])
    expect(statuses({ kind: 'running', done: 1, total: 3, codec: 'zstd/1', defining: false })).toEqual(['done', 'done', 'done', 'done', 'active'])
  })
  it('marks the step that failed', () => {
    expect(statuses({ kind: 'broken', error: { code: 'offline', detail: '' }, at: 'runtime' })).toEqual(['failed', 'pending', 'pending', 'pending', 'pending'])
    expect(statuses({ kind: 'ready', last: { kind: 'error', error: { code: 'run-failed', detail: '' }, at: 'compare' } })).toEqual(['done', 'done', 'done', 'done', 'failed'])
  })
})

describe('messages', () => {
  const codeErrors: ErrorCode[] = ['codec-syntax', 'codec-raised', 'codec-none', 'codec-duplicate', 'codec-bad-id', 'codec-builtin-id', 'codec-invalid', 'codec-needs-base', 'codec-timeout']
  const codes: ErrorCode[] = ['unsupported-browser', 'offline', 'runtime-load', 'library-install', 'stalled', 'file-too-large', 'tensor-too-large', 'unreadable-file', 'not-safetensors', 'unsupported-dtype', 'checkpoint-download', 'out-of-memory', 'run-failed', 'worker-failed', 'no-file', 'no-codec', 'no-presets', ...codeErrors]
  it('has a title and something to do for every code', () => {
    for (const code of codes) {
      const m = messageFor({ code, detail: '' })
      expect(m.title.length).toBeGreaterThan(10)
      expect(m.hint.length).toBeGreaterThan(10)
    }
  })
  it('says which failures need a reload of the runtime', () => {
    expect(codes.filter((code) => isFatal({ code, detail: '' }))).toEqual(['unsupported-browser', 'offline', 'runtime-load', 'library-install', 'stalled', 'out-of-memory', 'worker-failed'])
  })
  it("tells the visitor's code errors apart, each with its own message, and restarts the runtime only for the time limit", () => {
    expect(codes.filter((code) => isCodeError({ code, detail: '' }))).toEqual(codeErrors)
    expect(new Set(codeErrors.map((code) => messageFor({ code, detail: 'x/1' }).title)).size).toBe(codeErrors.length)
    expect(codes.filter((code) => restartsRuntime({ code, detail: '' }))).toEqual(['codec-timeout'])
    expect(messageFor({ code: 'codec-timeout', detail: '' }).title).toContain(`${CODE_SECONDS} s`)
    expect(messageFor({ code: 'codec-builtin-id', detail: 'zstd/1' }).title).toContain('zstd/1')
    expect(messageFor({ code: 'codec-duplicate', detail: 'mine/1' }).title).toContain('mine/1')
  })
  it("sums up an error of the visitor's code as its line and the last line Python printed", () => {
    const detail = 'Traceback (most recent call last):\n  File "my_codec.py", line 3, in f\n    return 1/0\nZeroDivisionError: division by zero'
    expect(codeSummary({ code: 'codec-raised', detail, line: 3 })).toBe('my_codec.py, line 3: ZeroDivisionError: division by zero')
    expect(codeSummary({ code: 'codec-none', detail: '', line: null })).toBe('')
  })
  it('names the limit in the too-large message', () => {
    expect(messageFor({ code: 'file-too-large', detail: '' }).title).toContain(`${MAX_FILE_BYTES / 2 ** 20} MiB`)
  })
  it('classifies what the worker throws', () => {
    const py = (last: string) => new Error(`Traceback (most recent call last):\n  File "x"\n${last}`)
    expect(classify(new TypeError('Failed to fetch'), 'runtime', true).code).toBe('runtime-load')
    expect(classify(new TypeError('Failed to fetch'), 'runtime', false).code).toBe('offline')
    expect(classify(new Error('x'), 'library', true).code).toBe('library-install')
    expect(classify(py('jabara.errors.ArchiveFormatError: f: not a valid safetensors file: header is not JSON'), 'run', true).code).toBe('not-safetensors')
    expect(classify(py("jabara.errors.ArchiveFormatError: f: not a valid safetensors file: tensor 'a' has the unsupported dtype 'F8_E4M3'"), 'run', true).code).toBe('unsupported-dtype')
    expect(classify(py('MemoryError'), 'run', true).code).toBe('out-of-memory')
    expect(classify(new RangeError('WebAssembly.Memory(): could not allocate memory'), 'run', true).code).toBe('out-of-memory')
    expect(classify(py('ValueError: bad'), 'run', true)).toEqual({ code: 'run-failed', detail: 'ValueError: bad' })
    expect(classify(new TypeError('Failed to fetch'), 'download', true).code).toBe('checkpoint-download')
    expect(classify(new Error('HTTP 404 for https://example.test/presets/step-100.jbr'), 'download', true).code).toBe('checkpoint-download')
    expect(classify(new TypeError('Failed to fetch'), 'download', false).code).toBe('offline')
  })
})

describe('consent line', () => {
  const preset = { id: 'step-100', title: 'Tiny GPT, step 100', file: 'b', step: 100, loss: 0, bytes: 2_700_109, parameters: 1 }
  const base = { ...preset, id: 'step-50', step: 50, bytes: 2_701_882 }
  it('names what will be downloaded, from where, and how much, before the runtime is loaded', () => {
    const text = consentText(false, { kind: 'preset', preset }, base, true)
    expect(text).toContain(`about ${DOWNLOAD_MB} MB`)
    expect(text).toContain('cdn.jsdelivr.net')
    expect(text).toContain('the checkpoint (2.6 MiB) and its base, the earlier checkpoint (2.6 MiB)')
    expect(text).toContain('Nothing is uploaded')
  })
  it('leaves out the earlier checkpoint when no delta codec is ticked, and the runtime once it is loaded', () => {
    const text = consentText(true, { kind: 'preset', preset }, base, false)
    expect(text).not.toContain('earlier')
    expect(text).not.toContain('MB the first time')
  })
  it("says the visitor's code runs on this device, and that the earlier checkpoint is read only if the codec needs it", () => {
    const text = consentText(false, { kind: 'preset', preset }, base, false, true)
    expect(text).toContain('and the earlier checkpoint (2.6 MiB), if your codec reads it. Your code runs on this device too. Nothing is uploaded.')
    expect(consentText(true, { kind: 'file', picked: { name: 'a', size: 1, roles: {} }, file: null }, null, false, true)).toContain('Your code runs on this device too.')
  })
  it('asks for a file before one is chosen, and says a chosen one stays on the device', () => {
    expect(consentText(true, { kind: 'file', picked: null, file: null }, null, false)).toContain('Choose a .safetensors file first')
    expect(consentText(true, { kind: 'file', picked: { name: 'a', size: 2 ** 20, roles: {} }, file: null }, null, false)).toContain('1.00 MiB, is read on this device and is not uploaded')
  })
})

describe('candidates', () => {
  it('groups the registry: zipnn is unavailable, deltas need a base, quantizers are lossy', () => {
    const group = (id: string) => CANDIDATES.find((c) => c.id === id)?.group
    expect(group('zstd/1')).toBe('lossless')
    expect(group('sub-delta/1')).toBe('delta')
    expect(group('quant8-log/1')).toBe('lossy')
    expect(group('zipnn/1')).toBe('unavailable')
  })
})

describe('presets', () => {
  const p = (step: number) => ({ id: `s${step}`, title: '', file: '', step, loss: 0, bytes: 0, parameters: 0 })
  const manifest = { run: {}, presets: [p(50), p(100)] } as unknown as Manifest
  it('takes the latest earlier step as the base', () => {
    expect(baseOf(manifest, p(100))?.step).toBe(50)
    expect(baseOf(manifest, p(50))).toBeNull()
  })
})

describe('environment', () => {
  const rows = environmentRows(environment, { userAgent: 'Mozilla/5.0 (test)', hardwareConcurrency: 8 }, 0.001)
  const labels = rows.map(([label]) => label)
  it('shows the browser and the versions of the runtime and the library', () => {
    expect(Object.fromEntries(rows)).toMatchObject({ 'Browser (user agent)': 'Mozilla/5.0 (test)', jabara: '0.1.0', Python: '3.13', numpy: '2' })
    expect(labels).toContain('Pyodide')
  })
  it('states the measured tick of the clock', () => {
    expect(rows.at(-1)).toEqual(['Clock tick, measured before the run', '1 ms'])
  })
  it('labels the processor count as the browser\'s report', () => {
    expect(rows.find(([label]) => /processors/i.test(label))).toEqual(['Logical processors, as the browser reports them', '8'])
  })
  it('leaves out what the WebAssembly build cannot measure', () => {
    expect(labels.filter((label) => /load|CPU|machine|platform/i.test(label))).toEqual([])
  })
})

describe('the device block', () => {
  const chrome = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
  const firefox = 'Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0'
  const safari = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1'
  const edge = `${chrome} Edg/131.0.2903.70`

  it('names the browser and its version from the user agent', () => {
    const names = [chrome, firefox, safari, edge, 'curl/8', chrome.replace('Chrome/', 'HeadlessChrome/')].map((userAgent) => browserName({ userAgent }))
    expect(names).toEqual([
      'Chrome 131.0.0.0',
      'Firefox 133.0',
      'Safari 18.1',
      'Edge 131.0.2903.70',
      'not recognized from the user agent',
      'Chrome 131.0.0.0',
    ])
  })

  it('names a Chromium-based browser by its client-hint brand, which the user agent hides behind Chrome', () => {
    const brands = [{ brand: 'Not.A/Brand', version: '99' }, { brand: 'Chromium', version: '131' }, { brand: 'Samsung Internet', version: '27' }]
    expect(browserName({ userAgent: chrome, userAgentData: { platform: 'Android', brands } })).toBe('Samsung Internet 27')
    expect(browserName({ userAgent: chrome, userAgentData: { platform: 'Linux', brands: brands.slice(0, 2) } })).toBe('Chromium 131')
  })

  it('takes the operating system from the client hints, then says navigator.platform is a legacy value', () => {
    expect(operatingSystem({ userAgent: chrome, platform: 'MacIntel', userAgentData: { platform: 'macOS' } })).toBe('macOS')
    expect(operatingSystem({ userAgent: safari, platform: 'MacIntel' })).toBe('MacIntel (navigator.platform, a legacy value)')
    expect(operatingSystem({ userAgent: firefox })).toBe('not reported')
  })

  it('says what a browser cannot tell, and fills the runtime in after the run', () => {
    const before = Object.fromEntries(deviceRows(null, { userAgent: firefox, hardwareConcurrency: 8 }))
    expect(before).toMatchObject({
      Browser: 'Firefox 133.0',
      'Logical processors, as the browser reports them': '8',
      'Memory, as the browser reports it': 'not reported by this browser',
      'Processor model': 'not available in a browser',
      Python: 'known after the run',
      Threads: 'known after the run',
    })
    const after = Object.fromEntries(deviceRows({ ...environment, threads: 1 }, { userAgent: chrome, deviceMemory: 8 }))
    expect(after).toMatchObject({
      'Memory, as the browser reports it': '8 GB, rounded by the browser',
      Pyodide: PYODIDE_VERSION,
      Python: '3.13',
      'Jabara, the wheel that ran': '0.1.0',
      Threads: '1: Pyodide runs Python on one thread',
    })
  })

  it('has the same rows before and after the run, so that filling it in moves nothing', () => {
    const labels = (e: typeof environment | null) => deviceRows(e, { userAgent: chrome }).map(([label]) => label)
    expect(labels(environment)).toEqual(labels(null))
  })

  it('adds the same facts to the environment table', () => {
    const rows = Object.fromEntries(environmentRows(environment, { userAgent: safari, platform: 'iPhone' }, 0.001))
    expect(rows).toMatchObject({
      Browser: 'Safari 18.1',
      'Operating system, as the browser reports it': 'iPhone (navigator.platform, a legacy value)',
      'Processor model': 'not available in a browser',
    })
  })
})
