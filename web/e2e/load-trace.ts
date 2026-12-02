import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import type { BrowserContext, Page, TestInfo, Worker } from '@playwright/test'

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

const short = (url: string) => url.replace(/^https:\/\/cdn\.jsdelivr\.net\/pyodide\/v[^/]+\/full\//, 'cdn:').replace(/^http:\/\/127\.0\.0\.1:\d+\//, 'site:')

/** A stage the page reports for longer than this is far past normal (the packages step takes under a second in CI). */
const STUCK_MS = 10_000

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
const WORKER_HOOK = () => {
  const g = self as any
  const kept: string[] = (g.__loadTrace = [])
  const now = () => Math.round(performance.now())
  const say = (s: string) => {
    kept.push(`${now()} ${s}`)
    if (kept.length > 400) kept.shift()
  }
  const wasm = WebAssembly as any
  let n = 0
  for (const name of ['instantiate', 'instantiateStreaming']) {
    const native = wasm[name]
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
      const body = response.arrayBuffer.bind(response)
      response.arrayBuffer = async () => {
        const bytes = await body()
        say(`fetch ${url} body ${bytes.byteLength} bytes ${now() - started} ms`)
        return bytes
      }
      return response
    } catch (e) {
      say(`fetch ${url} failed ${String(e)}`)
      throw e
    }
  }
  let last = now()
  setInterval(() => {
    const t = now()
    if (t - last > 1500) say(`event loop blocked ${t - last} ms`)
    last = t
  }, 500)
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
  const events: Event[] = []
  const event = (kind: string, data: Record<string, unknown> = {}) => events.push({ t: Date.now() - started, kind, ...data })
  await context.exposeBinding('__loadTraceNote', (_source, m: Record<string, unknown>) => event('page', m))
  await context.addInitScript(PAGE_HOOK)
  page.on('requestfinished', (r) => event('request done', { url: short(r.url()) }))
  page.on('requestfailed', (r) => event('request failed', { url: short(r.url()), error: r.failure()?.errorText }))
  page.on('pageerror', (e) => event('page error', { message: String(e).slice(0, 300) }))
  page.on('crash', () => event('crash'))
  page.on('worker', (w: Worker) => {
    event('worker started', { url: short(w.url()) })
    w.on('close', () => event('worker closed', { url: short(w.url()) }))
    w.on('console', (m) => event('worker console', { text: m.text().slice(0, 300) }))
    w.evaluate(WORKER_HOOK).catch((e) => event('worker hook failed', { error: String(e).slice(0, 200) }))
  })
  // Two snapshots 6 s apart while a stage lasts too long: the difference in CPU time names the busy threads.
  let snapshots = 0
  let lastSnapshot = 0
  const watch = setInterval(() => {
    const stage = events.findLast((e) => e.kind === 'page' && e.ev === 'message' && (e.type === 'stage' || e.type === 'ready'))
    if (stage?.type !== 'stage' || Date.now() - started - stage.t < STUCK_MS || snapshots >= 2 || Date.now() - lastSnapshot < 6000) return
    snapshots++
    lastSnapshot = Date.now()
    event('stuck', { stage: stage.stage, loadavg: loadavg(), threads: threads() })
    for (const w of page.workers()) {
      const asked = Date.now()
      const answer = Promise.race([w.evaluate(() => (self as any).__loadTrace?.slice(-30)), new Promise((r) => setTimeout(() => r('no answer in 5 s'), 5000))])
      answer.then(
        (kept) => event('stuck worker', { url: short(w.url()), answeredMs: Date.now() - asked, kept }),
        (e) => event('stuck worker', { url: short(w.url()), error: String(e).slice(0, 200) }),
      )
    }
  }, 2000)
  watch.unref()
  return {
    event,
    async attachIfFailed(testInfo) {
      clearInterval(watch)
      if (testInfo.status === testInfo.expectedStatus) return
      for (const w of page.isClosed() ? [] : page.workers()) {
        const kept = await Promise.race([w.evaluate(() => (self as any).__loadTrace ?? []), new Promise((r) => setTimeout(() => r('no answer in 5 s'), 5000))]).catch(String)
        event('worker log', { url: short(w.url()), kept })
      }
      event('end', { loadavg: loadavg() })
      // Into the test's output directory, which CI uploads when a test fails.
      const path = testInfo.outputPath('load-trace.json')
      writeFileSync(path, JSON.stringify(events, null, 1))
      await testInfo.attach('load-trace', { path, contentType: 'application/json' })
    },
  }
}
