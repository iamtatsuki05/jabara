import { describe, expect, it } from 'vitest'
import { CANDIDATES, MAX_FILE_BYTES, MAX_TENSOR_VALUES } from '../src/demo/config'
import { classify, isFatal, messageFor, type ErrorCode } from '../src/demo/errors'
import { baseOf, environmentRows, type Manifest } from '../src/demo/page'
import { roleFor, rolesFor } from '../src/demo/roles'
import { checkSize, inspect, isError, readHeader } from '../src/demo/safetensors'
import { initial, reduce, type Event, type Outcome, type State } from '../src/demo/state'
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
const run = (state: State, ...events: Event[]) => events.reduce(reduce, state)

describe('state machine', () => {
  const ready = run(initial, { type: 'load' }, { type: 'stage', stage: 'packages' }, { type: 'ready', seconds: 2 })
  it('goes from idle through loading to ready, and through running to a result', () => {
    expect(ready).toEqual({ kind: 'ready', loadSeconds: 2, outcome: null, error: null })
    const done = run(ready, { type: 'run', total: 2 }, { type: 'progress', done: 1, total: 2, codec: 'zstd/1' }, { type: 'result', outcome })
    expect(done).toEqual({ kind: 'ready', loadSeconds: 2, outcome, error: null })
  })
  it('does not start a run before the runtime is ready, or a second load while loading', () => {
    expect(run(initial, { type: 'run', total: 1 })).toBe(initial)
    const loading = run(initial, { type: 'load' })
    expect(run(loading, { type: 'load' })).toBe(loading)
  })
  it('ignores a late message', () => {
    expect(run(ready, { type: 'result', outcome })).toBe(ready)
    expect(run(initial, { type: 'ready', seconds: 1 })).toBe(initial)
  })
  it('breaks on a fatal error during loading and allows another load', () => {
    const broken = run(initial, { type: 'load' }, { type: 'error', error: { code: 'runtime-load', detail: '' } })
    expect(broken.kind).toBe('broken')
    expect(run(broken, { type: 'load' }).kind).toBe('loading')
  })
  it('keeps the runtime ready after a file error and clears it on the next run', () => {
    const failed = run(ready, { type: 'run', total: 1 }, { type: 'error', error: { code: 'not-safetensors', detail: 'x' } })
    expect(failed).toMatchObject({ kind: 'ready', error: { code: 'not-safetensors' }, outcome: null })
    expect(run(failed, { type: 'run', total: 1 }).kind).toBe('running')
  })
  it('breaks on out of memory during a run', () => {
    expect(run(ready, { type: 'run', total: 1 }, { type: 'error', error: { code: 'out-of-memory', detail: '' } }).kind).toBe('broken')
  })
})

describe('messages', () => {
  const codes: ErrorCode[] = ['unsupported-browser', 'offline', 'runtime-load', 'library-install', 'stalled', 'file-too-large', 'tensor-too-large', 'unreadable-file', 'not-safetensors', 'unsupported-dtype', 'out-of-memory', 'run-failed']
  it('has a title and something to do for every code', () => {
    for (const code of codes) {
      const m = messageFor({ code, detail: '' })
      expect(m.title.length).toBeGreaterThan(10)
      expect(m.hint.length).toBeGreaterThan(10)
    }
  })
  it('says which failures need a reload of the runtime', () => {
    expect(codes.filter((code) => isFatal({ code, detail: '' }))).toEqual(['unsupported-browser', 'offline', 'runtime-load', 'library-install', 'stalled', 'out-of-memory'])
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
    expect(Object.fromEntries(rows)).toMatchObject({ 'Browser (user agent)': 'Mozilla/5.0 (test)', jabara: '0.0.1', Python: '3.13', numpy: '2' })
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
