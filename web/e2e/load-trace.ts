import { readdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs'
import type { BrowserContext, Page, Request, TestInfo, Worker } from '@playwright/test'

/**
 * A record of what the demo's load waited for, kept in memory and attached only to a test that fails. WebKit in CI has
 * hung a few times on the packages step, where the page shows nothing but the step's name, and probes of about 1,300
 * loads did not reproduce it. The next hang should say which of these it was: a request the CDN route did not answer,
 * a fetch whose body never arrived, a WebAssembly instantiation that never ended, a worker whose event loop stopped,
 * or a runner busy with something else.
 */
export interface LoadTrace {
  event(kind: string, data?: Record<string, unknown>): void
  attachIfFailed(testInfo: TestInfo): Promise<void>
}

interface Event {
  t: number
  kind: string
  [key: string]: unknown
}

export const short = (url: string) => url.replace(/^https:\/\/cdn\.jsdelivr\.net\/pyodide\/v[^/]+\/full\//, 'cdn:').replace(/^http:\/\/127\.0\.0\.1:\d+\//, 'site:')

/** A stage the page reports for longer than this is far past normal (the packages step takes under a second in CI). */
const STUCK_MS = 10_000

/**
 * The trace keeps its first and its last events, this many of each. A failed demo test records 70 to 134 events, so
 * this cuts only a trace that ran away, such as a worker that logs without end.
 */
const KEEP = 500

// Runs in the page before its scripts: every message between the page and its workers, and their ends.
const PAGE_HOOK = () => {
  const w = window as any
  const Native = w.Worker
  let n = 0
  const note = (m: Record<string, unknown>) => void w.__loadTraceNote?.(m)?.catch?.(() => {})
  w.Worker = class extends Native {
    constructor(url: unknown, options: unknown) {
      super(url, options)
      const id = ++n
      this.__id = id
      note({ ev: 'new', id })
      this.addEventListener('message', (e: MessageEvent) => {
        const d = e.data ?? {}
        if (d.type !== 'alive') note({ ev: 'message', id, type: d.type, stage: d.stage, code: d.error?.code })
      })
      this.addEventListener('error', (e: ErrorEvent) => note({ ev: 'error', id, message: e.message }))
    }
    postMessage(m: any, transfer?: unknown) {
      note({ ev: 'post', id: this.__id, type: m?.type })
      return super.postMessage(m, transfer)
    }
    terminate() {
      note({ ev: 'terminate', id: this.__id })
      return super.terminate()
    }
  }
}

// Runs in each worker: fetches, WebAssembly instantiations, and a heartbeat that shows whether the event loop runs.
// Its times are on the Node side's clock: milliseconds since the fixture started (`origin`), as every other event's.
const WORKER_HOOK = (origin: number) => {
  const g = self as any
  const kept: string[] = (g.__loadTrace = [])
  const now = () => Math.round(performance.timeOrigin + performance.now() - origin)
  g.__loadTraceNow = now
  const say = (s: string) => {
    kept.push(`${now()} ${s}`)
    if (kept.length > 400) kept.shift()
  }
  const wasm = WebAssembly as any
  let n = 0
  for (const name of ['instantiate', 'instantiateStreaming']) {
    const native = wasm[name]
    if (typeof native !== 'function') continue
    wasm[name] = function (this: unknown, source: any, ...rest: unknown[]) {
      const id = ++n
      const size = source?.byteLength ?? (source instanceof WebAssembly.Module ? 'module' : 'stream')
      const started = now()
      say(`${name} #${id} ${size} start`)
      const result = native.call(this, source, ...rest)
      result.then(
        () => say(`${name} #${id} end ${now() - started} ms`),
        (e: unknown) => say(`${name} #${id} failed ${String(e)}`),
      )
      return result
    }
  }
  const nativeFetch = g.fetch
  g.fetch = async (input: any, init: unknown) => {
    const url = String(input?.url ?? input).replace(/^https:\/\/cdn\.jsdelivr\.net\/pyodide\/v[^/]+\/full\//, 'cdn:')
    const started = now()
    say(`fetch ${url} start`)
    try {
      const response = await nativeFetch(input, init)
      say(`fetch ${url} ${response.status} headers ${now() - started} ms`)
      if (response.body === null) return response
      // Through the stream, as the page's own byte counter does, so that the end of the body is seen whichever of the two
      // wraps the other.
      let bytes = 0
      const counted = response.body.pipeThrough(
        new TransformStream<Uint8Array, Uint8Array>({
          transform(chunk, controller) {
            bytes += chunk.byteLength
            controller.enqueue(chunk)
          },
          flush() {
            say(`fetch ${url} body ${bytes} bytes ${now() - started} ms`)
          },
        }),
      )
      return new Response(counted, { status: response.status, statusText: response.statusText, headers: response.headers })
    } catch (e) {
      say(`fetch ${url} failed ${String(e)}`)
      throw e
    }
  }
  g.__loadTraceTick = now()
  setInterval(() => {
    const t = now()
    if (t - g.__loadTraceTick > 1500) say(`event loop blocked ${t - g.__loadTraceTick} ms`)
    g.__loadTraceTick = t
  }, 500)
  say('hooked')
}

/** Every thread of the browser's processes, with its state and CPU time so far: who was running when a load stuck. */
function threads(): string[] {
  if (process.platform !== 'linux') return []
  const rows: string[] = []
  for (const pid of readdirSync('/proc').filter((d) => /^\d+$/.test(d))) {
    try {
      if (!/WebKit|MiniBrowser|firefox|chrom|Web Content|Isolated/i.test(readFileSync(`/proc/${pid}/comm`, 'utf8'))) continue
      for (const tid of readdirSync(`/proc/${pid}/task`)) {
        const stat = readFileSync(`/proc/${pid}/task/${tid}/stat`, 'utf8')
        const close = stat.lastIndexOf(')')
        const fields = stat.slice(close + 2).split(' ')
        const cpu = (Number(fields[11]) + Number(fields[12])) / 100
        rows.push(`${pid}/${tid} ${stat.slice(stat.indexOf('(') + 1, close)} ${fields[0]} cpu ${cpu.toFixed(2)} s`)
      }
    } catch {
      // The process or thread ended while it was read.
    }
  }
  return rows
}

const loadavg = () => {
  try {
    return readFileSync('/proc/loadavg', 'utf8').trim()
  } catch {
    return ''
  }
}

export async function traceLoad(context: BrowserContext, page: Page): Promise<LoadTrace> {
  const started = Date.now()
  const head: Event[] = []
  const tail: Event[] = []
  let dropped = 0
  const event = (kind: string, data: Record<string, unknown> = {}) => {
    const e = { t: Date.now() - started, kind, ...data }
    if (head.length < KEEP) return void head.push(e)
    tail.push(e)
    if (tail.length > KEEP) {
      tail.shift()
      dropped++
    }
  }
  const all = () => [...head, ...tail]
  await context.exposeBinding('__loadTraceNote', (_source, m: Record<string, unknown>) => event('page', m))
  await context.addInitScript(PAGE_HOOK)
  const pending = new Map<Request, number>()
  const done = (r: Request) => {
    const since = pending.get(r)
    pending.delete(r)
    return since === undefined ? {} : { ms: Date.now() - started - since }
  }
  page.on('request', (r) => {
    pending.set(r, Date.now() - started)
    event('request', { url: short(r.url()) })
  })
  page.on('requestfinished', (r) => event('request done', { url: short(r.url()), ...done(r) }))
  page.on('requestfailed', (r) => event('request failed', { url: short(r.url()), error: r.failure()?.errorText, ...done(r) }))
  page.on('pageerror', (e) => event('page error', { message: String(e).slice(0, 300) }))
  page.on('crash', () => event('crash'))
  // Workers are numbered in the order Playwright reports them, which is the order the page creates them: worker 1 here
  // is id 1 in the page's events, unless a worker fails before Playwright sees it.
  const numbers = new Map<Worker, number>()
  page.on('worker', (w: Worker) => {
    const worker = numbers.size + 1
    numbers.set(w, worker)
    event('worker started', { worker, url: short(w.url()) })
    w.on('close', () => event('worker closed', { worker }))
    w.on('console', (m) => event('worker console', { worker, text: m.text().slice(0, 300) }))
    w.evaluate(WORKER_HOOK, started).catch((e) => event('worker hook failed', { worker, error: String(e).slice(0, 200) }))
  })
  const ask = (w: Worker, what: () => unknown) =>
    Promise.race([w.evaluate(what), new Promise((r) => setTimeout(() => r('no answer in 5 s'), 5000))]).catch((e) => `error: ${String(e).slice(0, 200)}`)
  // Two snapshots 6 s apart while a stage lasts too long: the difference in CPU time names the busy threads.
  let snapshots = 0
  let lastSnapshot = 0
  const watch = setInterval(() => {
    // The load is on a stage until the worker is ready, fails, or is terminated.
    const stage = all().findLast((e) => e.kind === 'page' && (e.ev === 'terminate' || (e.ev === 'message' && ['stage', 'ready', 'error'].includes(String(e.type)))))
    if (stage?.type !== 'stage' || Date.now() - started - stage.t < STUCK_MS || snapshots >= 2 || Date.now() - lastSnapshot < 6000) return
    snapshots++
    lastSnapshot = Date.now()
    event('stuck', { stage: stage.stage, page: stage.id, loadavg: loadavg(), threads: threads() })
    for (const w of page.workers()) {
      const asked = Date.now()
      // The whole log now: the page terminates a worker that stalls (STALL_SECONDS) before the test ends. The time since the
      // last heartbeat says whether the event loop runs, even where the browser answers an evaluation in a blocked worker.
      void ask(w, () => ({ msSinceHeartbeat: (self as any).__loadTraceNow?.() - (self as any).__loadTraceTick, kept: (self as any).__loadTrace })).then((reply) =>
        event('stuck worker', { worker: numbers.get(w), answeredMs: Date.now() - asked, reply }),
      )
    }
  }, 2000)
  watch.unref()
  return {
    event,
    async attachIfFailed(testInfo) {
      clearInterval(watch)
      if (testInfo.status === testInfo.expectedStatus) return
      for (const w of page.isClosed() ? [] : page.workers()) event('worker log', { worker: numbers.get(w), kept: await ask(w, () => (self as any).__loadTrace ?? []) })
      const now = Date.now() - started
      event('end', { loadavg: loadavg(), pending: [...pending].map(([r, since]) => ({ url: short(r.url()), ageMs: now - since })) })
      const trace = dropped ? [...head, { t: tail[0].t, kind: 'dropped', count: dropped }, ...tail] : all()
      // Attached by path, which copies the file beside the screenshot in the directory CI uploads; then the original goes.
      const path = testInfo.outputPath('load-trace.json')
      writeFileSync(path, JSON.stringify(trace, null, 1))
      await testInfo.attach('load-trace', { path, contentType: 'application/json' })
      unlinkSync(path)
    },
  }
}
