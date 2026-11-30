import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Runtime, type Handlers } from '../src/demo/client'
import { CODE_SECONDS, STALL_SECONDS } from '../src/demo/config'
import type { DemoError } from '../src/demo/errors'
import { countingFetch } from '../src/demo/heartbeat'
import type { Request, Response as WorkerResponse } from '../src/demo/protocol'

/** Stands in for the module worker: records what the page sends and lets a test answer as the worker. */
class FakeWorker {
  static last: FakeWorker
  sent: Request[] = []
  terminated = false
  onmessage: ((e: MessageEvent<WorkerResponse>) => void) | null = null
  onerror: ((e: ErrorEvent) => void) | null = null
  constructor() {
    FakeWorker.last = this
  }
  postMessage(m: Request): void {
    this.sent.push(m)
  }
  terminate(): void {
    this.terminated = true
  }
  answer(m: WorkerResponse): void {
    this.onmessage?.({ data: m } as MessageEvent<WorkerResponse>)
  }
}

function runtime(): { rt: Runtime; errors: DemoError[] } {
  const errors: DemoError[] = []
  const handlers: Handlers = { stage: () => {}, ready: () => {}, progress: () => {}, defining: () => {}, defined: () => {}, result: () => {}, error: (e) => errors.push(e) }
  return { rt: new Runtime(handlers), errors }
}

describe('stall detection', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.stubGlobal('Worker', FakeWorker)
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('does not cut off a download that keeps receiving bytes, however long it takes', () => {
    const { rt, errors } = runtime()
    rt.load('http://example.test/')
    FakeWorker.last.answer({ type: 'stage', stage: 'runtime' })
    for (let t = 0; t < 10 * STALL_SECONDS; t += STALL_SECONDS / 2) {
      vi.advanceTimersByTime((STALL_SECONDS / 2) * 1000)
      FakeWorker.last.answer({ type: 'alive' })
    }
    expect(errors).toEqual([])
  })

  it('reports a stall after STALL_SECONDS with no sign of progress', () => {
    const { rt, errors } = runtime()
    rt.load('http://example.test/')
    FakeWorker.last.answer({ type: 'alive' })
    vi.advanceTimersByTime(STALL_SECONDS * 1000 - 1)
    expect(errors).toEqual([])
    vi.advanceTimersByTime(1)
    expect(errors.map((e) => e.code)).toEqual(['stalled'])
    expect(FakeWorker.last.terminated).toBe(true)
  })
})

describe("the time limit on the visitor's code", () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.stubGlobal('Worker', FakeWorker)
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })
  const started = () => {
    const { rt, errors } = runtime()
    rt.load('http://example.test/')
    FakeWorker.last.answer({ type: 'ready', seconds: 1 })
    rt.run({ kind: 'preset', url: 'p' }, null, ['zstd/1'], 'code')
    return { rt, errors, worker: FakeWorker.last }
  }

  it('sends the code with the run', () => {
    const { worker } = started()
    expect(worker.sent.at(-1)).toMatchObject({ type: 'run', codecs: ['zstd/1'], code: 'code' })
  })
  it('stops the worker when the code runs past the limit while it registers its codecs', () => {
    const { errors, worker } = started()
    worker.answer({ type: 'defining' })
    vi.advanceTimersByTime(CODE_SECONDS * 1000 - 1)
    expect(errors).toEqual([])
    vi.advanceTimersByTime(1)
    expect(errors.map((e) => e.code)).toEqual(['codec-timeout'])
    expect(worker.terminated).toBe(true)
  })
  it("counts only the visitor's code: a built-in codec may take longer, and each of the visitor's codecs gets the full limit", () => {
    const { errors, worker } = started()
    worker.answer({ type: 'defining' })
    vi.advanceTimersByTime(CODE_SECONDS * 500)
    worker.answer({ type: 'defined', codecs: [{ id: 'mine/1', lossless: true, needsBase: false }] })
    worker.answer({ type: 'progress', done: 0, total: 2, codec: 'zstd/1' })
    for (let t = 0; t < 3; t++) {
      vi.advanceTimersByTime(CODE_SECONDS * 1000)
      worker.answer({ type: 'alive' })
    }
    worker.answer({ type: 'progress', done: 1, total: 2, codec: 'mine/1' })
    vi.advanceTimersByTime(CODE_SECONDS * 1000 - 1)
    worker.answer({ type: 'result', report: {}, stats: { heapBytes: 0, rawBytes: 0, seconds: 0, timerResolution: 0 } })
    vi.advanceTimersByTime(CODE_SECONDS * 1000)
    expect(errors).toEqual([])
    expect(worker.terminated).toBe(false)
  })
  it("stops the worker when one of the visitor's codecs runs past the limit", () => {
    const { errors, worker } = started()
    worker.answer({ type: 'defining' })
    worker.answer({ type: 'defined', codecs: [{ id: 'mine/1', lossless: true, needsBase: false }] })
    worker.answer({ type: 'progress', done: 1, total: 2, codec: 'mine/1' })
    vi.advanceTimersByTime(CODE_SECONDS * 1000)
    expect(errors.map((e) => e.code)).toEqual(['codec-timeout'])
    expect(worker.terminated).toBe(true)
  })
})

describe('errors', () => {
  beforeEach(() => vi.stubGlobal('Worker', FakeWorker))
  afterEach(() => vi.unstubAllGlobals())

  it('keeps the worker after an error that leaves it usable, so the next run reaches it', () => {
    const { rt } = runtime()
    rt.load('http://example.test/')
    const worker = FakeWorker.last
    worker.answer({ type: 'ready', seconds: 1 })
    for (const code of ['file-too-large', 'unreadable-file', 'not-safetensors', 'unsupported-dtype', 'run-failed'] as const) {
      rt.run({ kind: 'preset', url: 'p' }, null, ['raw/1'], null)
      worker.answer({ type: 'error', error: { code, detail: '' } })
    }
    rt.run({ kind: 'preset', url: 'p' }, null, ['raw/1'], null)
    expect(worker.terminated).toBe(false)
    expect(worker.sent.filter((m) => m.type === 'run')).toHaveLength(6)
  })

  it('ends the worker after an error that leaves it unusable', () => {
    const { rt } = runtime()
    rt.load('http://example.test/')
    FakeWorker.last.answer({ type: 'error', error: { code: 'out-of-memory', detail: '' } })
    expect(FakeWorker.last.terminated).toBe(true)
  })
})

describe('countingFetch', () => {
  it('passes the body through unchanged and reports each chunk as it arrives', async () => {
    const chunks = ['pyodide', '.asm', '.wasm'].map((s) => new TextEncoder().encode(s))
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        chunks.forEach((chunk) => c.enqueue(chunk))
        c.close()
      },
    })
    const upstream = async () => new Response(body, { status: 200, headers: { 'content-type': 'application/wasm' } })
    const seen: number[] = []
    const response = await countingFetch(upstream as typeof fetch, (n) => seen.push(n))('https://cdn.test/pyodide.asm.wasm')
    expect(response.headers.get('content-type')).toBe('application/wasm')
    expect(response.status).toBe(200)
    expect(await response.text()).toBe('pyodide.asm.wasm')
    expect(seen).toEqual([7, 4, 5])
  })
})
