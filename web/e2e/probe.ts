// PROBE ONLY (pull request "probe: ..., do not merge"). Records what the demo's load waits for, from the test harness:
// requests and the CDN route, the page's console, every message between the page and its worker, the worker's
// lifecycle, WebAssembly compilation and the event loop inside the worker, and the runner's load.
import { execFileSync } from 'node:child_process'
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { cpus } from 'node:os'
import type { BrowserContext, Page, TestInfo, Worker } from '@playwright/test'

export interface Ev {
  t: number
  k: string
  [key: string]: unknown
}

let current: ((k: string, data?: Record<string, unknown>) => void) | null = null

/** Called by the CDN route of cdn-fixture.ts. */
export function routeEvent(k: string, data: Record<string, unknown>): void {
  current?.(k, data)
}

const short = (u: string) => u.replace(/^https:\/\/cdn\.jsdelivr\.net\/pyodide\/v[^/]+\/full\//, 'cdn:').replace(/^http:\/\/127\.0\.0\.1:4173\//, 'site:')

const HZ = 100
let prevTicks = new Map<string, number>()
let prevAt = 0

/** CPU of each thread since the last sample, from /proc, as a share of one CPU: the threads that used most. */
function threads(): string {
  const now = Date.now()
  const ticks = new Map<string, number>()
  const names = new Map<string, string>()
  for (const pid of readdirSync('/proc').filter((d) => /^\d+$/.test(d))) {
    let tids: string[] = []
    try {
      tids = readdirSync(`/proc/${pid}/task`)
    } catch {
      continue
    }
    for (const tid of tids) {
      try {
        const st = readFileSync(`/proc/${pid}/task/${tid}/stat`, 'utf8')
        const close = st.lastIndexOf(')')
        const f = st.slice(close + 2).split(' ')
        const key = `${pid}/${tid}`
        ticks.set(key, Number(f[11]) + Number(f[12]))
        names.set(key, st.slice(st.indexOf('(') + 1, close))
      } catch {}
    }
  }
  const dt = (now - prevAt) / 1000
  const out = prevAt === 0 ? [] : [...ticks].map(([k, v]) => [k, (v - (prevTicks.get(k) ?? v)) / HZ / dt] as const).filter(([, u]) => u >= 0.2)
  prevTicks = ticks
  prevAt = now
  return out
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([k, u]) => `${names.get(k)}:${k}:${Math.round(u * 100)}%`)
    .join(' ')
}

/** Every thread of the browser's processes: name, state, kernel wait channel, CPU seconds so far. */
export function browserThreads(): string[] {
  if (process.platform !== 'linux') return []
  const out: string[] = []
  for (const pid of readdirSync('/proc').filter((d) => /^\d+$/.test(d))) {
    let comm = ''
    try {
      comm = readFileSync(`/proc/${pid}/comm`, 'utf8').trim()
    } catch {
      continue
    }
    if (!/WebKit|MiniBrowser|pw_run|firefox|chrom|Web Content|Isolated/i.test(comm)) continue
    let tids: string[] = []
    try {
      tids = readdirSync(`/proc/${pid}/task`)
    } catch {
      continue
    }
    for (const tid of tids) {
      try {
        const st = readFileSync(`/proc/${pid}/task/${tid}/stat`, 'utf8')
        const close = st.lastIndexOf(')')
        const f = st.slice(close + 2).split(' ')
        let wchan = ''
        try {
          wchan = readFileSync(`/proc/${pid}/task/${tid}/wchan`, 'utf8').trim()
        } catch {}
        out.push(`${comm}:${pid}/${tid} ${st.slice(st.indexOf('(') + 1, close)} ${f[0]} ${wchan} cpu=${((Number(f[11]) + Number(f[12])) / HZ).toFixed(2)}s`)
      } catch {}
    }
  }
  return out
}

function machine(): Record<string, unknown> {
  if (process.platform !== 'linux') return {}
  const read = (p: string) => {
    try {
      return readFileSync(p, 'utf8')
    } catch {
      return ''
    }
  }
  const mem = read('/proc/meminfo')
  return {
    load: read('/proc/loadavg').trim(),
    memAvailMB: Math.round(Number(/MemAvailable:\s+(\d+)/.exec(mem)?.[1] ?? 0) / 1024),
    threads: threads(),
  }
}

let printedOnce = false
function once(): void {
  if (printedOnce) return
  printedOnce = true
  let shm = ''
  try {
    shm = execFileSync('df', ['-h', '/dev/shm'], { encoding: 'utf8' }).replace(/\n/g, ' | ')
  } catch {}
  console.log(`PROBE-MACHINE cpus=${cpus().length} model=${cpus()[0]?.model} shm=${shm} ${JSON.stringify(machine())}`)
}

/** Installed in each worker from the test: WebAssembly calls, fetches, and a heartbeat of the worker's event loop. */
const HOOK = () => {
  const g = self as any
  if (g.__probe) return 'again'
  const log: string[] = (g.__probe = [])
  const T = () => Math.round(performance.now())
  const say = (s: string) => {
    const line = `${T()} ${s}`
    log.push(line)
    console.log(`[probe] ${line}`)
  }
  const W = WebAssembly as any
  let n = 0
  for (const name of ['instantiate', 'compile', 'instantiateStreaming', 'compileStreaming']) {
    const orig = W[name]
    W[name] = function (this: unknown, src: any, ...rest: unknown[]) {
      const id = ++n
      const size = src instanceof WebAssembly.Module ? 'module' : (src?.byteLength ?? (src?.url ? `stream:${src.url}` : typeof src))
      const s = T()
      say(`wasm-${name}-start #${id} ${size}`)
      const p = orig.call(this, src, ...rest)
      p.then(
        () => say(`wasm-${name}-end #${id} ${size} ${T() - s}ms`),
        (e: unknown) => say(`wasm-${name}-fail #${id} ${String(e)}`),
      )
      return p
    }
  }
  const OrigModule = W.Module
  const OrigInstance = W.Instance
  W.Module = function (bytes: any) {
    const s = T()
    const m = new OrigModule(bytes)
    if (T() - s > 5 || bytes?.byteLength > 4096) say(`wasm-Module-sync ${bytes?.byteLength} ${T() - s}ms`)
    return m
  }
  W.Module.prototype = OrigModule.prototype
  Object.setPrototypeOf(W.Module, OrigModule)
  W.Instance = function (m: unknown, imports: unknown) {
    const s = T()
    const i = new OrigInstance(m, imports)
    if (T() - s > 5) say(`wasm-Instance-sync ${T() - s}ms`)
    return i
  }
  W.Instance.prototype = OrigInstance.prototype
  Object.setPrototypeOf(W.Instance, OrigInstance)
  const f = g.fetch
  g.fetch = async (input: any, init: unknown) => {
    const u = String(input?.url ?? input).replace(/^https:\/\/cdn\.jsdelivr\.net\/pyodide\/v[^/]+\/full\//, 'cdn:')
    const s = T()
    say(`fetch-start ${u}`)
    try {
      const r = await f(input, init)
      say(`fetch-head ${u} ${r.status} ${T() - s}ms`)
      const ab = r.arrayBuffer.bind(r)
      r.arrayBuffer = async () => {
        const b = await ab()
        say(`fetch-body ${u} ${b.byteLength} ${T() - s}ms`)
        return b
      }
      return r
    } catch (e) {
      say(`fetch-fail ${u} ${String(e)}`)
      throw e
    }
  }
  let last = T()
  let ticks = 0
  setInterval(() => {
    const now = T()
    if (now - last > 1500) say(`gap ${now - last}ms`)
    last = now
    if (++ticks % 10 === 0) say('tick')
  }, 500)
  say('hooked')
  return 'hooked'
}

const INIT = () => {
  const w = window as any
  const Orig = w.Worker
  let n = 0
  const send = (m: Record<string, unknown>) => {
    try {
      void w.__probeMsg({ ...m, at: Date.now() })
    } catch {}
  }
  w.Worker = class extends Orig {
    __id: number
    constructor(url: unknown, options: unknown) {
      super(url, options)
      this.__id = ++n
      send({ ev: 'new', id: this.__id })
      this.addEventListener('message', (e: MessageEvent) => {
        const d = e.data ?? {}
        send({ ev: 'msg', id: this.__id, type: d.type, stage: d.stage, code: d.error?.code, detail: d.error?.detail })
      })
      this.addEventListener('error', (e: ErrorEvent) => send({ ev: 'error', id: this.__id, msg: e.message }))
      this.addEventListener('messageerror', () => send({ ev: 'messageerror', id: this.__id }))
    }
    postMessage(m: any, t?: unknown) {
      send({ ev: 'post', id: this.__id, type: m?.type })
      return super.postMessage(m, t)
    }
    terminate() {
      send({ ev: 'terminate', id: this.__id })
      return super.terminate()
    }
  }
}

export interface Probe {
  log: Ev[]
  add(k: string, data?: Record<string, unknown>): void
}

export async function startProbe(context: BrowserContext, page: Page): Promise<Probe> {
  once()
  const start = Date.now()
  const log: Ev[] = []
  const add = (k: string, data: Record<string, unknown> = {}) => log.push({ t: Date.now() - start, k, ...data })
  current = add
  await context.exposeBinding('__probeMsg', (_source, m: Record<string, unknown>) => add('msg', { ...m, lag: Date.now() - (m.at as number) }))
  await context.addInitScript(INIT)
  page.on('request', (r) => add('req', { url: short(r.url()), m: r.method() }))
  page.on('requestfinished', (r) => add('reqdone', { url: short(r.url()), end: Math.round(r.timing().responseEnd) }))
  page.on('requestfailed', (r) => add('reqfail', { url: short(r.url()), err: r.failure()?.errorText }))
  page.on('console', (m) => {
    if (!m.text().startsWith('[probe]')) add('console', { type: m.type(), text: m.text().slice(0, 300) })
  })
  page.on('pageerror', (e) => add('pageerror', { msg: String(e).slice(0, 300) }))
  page.on('crash', () => add('crash'))
  page.on('worker', (w: Worker) => {
    add('worker', { url: short(w.url()) })
    w.on('close', () => add('workerclose', { url: short(w.url()) }))
    w.on('console', (m) => add('wconsole', { text: m.text().slice(0, 300) }))
    w.evaluate(HOOK).then(
      (r) => add('hook', { r }),
      (e) => add('hookfail', { e: String(e).slice(0, 200) }),
    )
  })
  let snapped = 0
  const timer = setInterval(() => {
    add('machine', machine())
    // A load on one stage for more than 10 s (the packages step takes about 0.5 s): record the threads, twice, 6 s
    // apart, and ask each worker whether its event loop still answers.
    const stages = log.filter((e) => e.k === 'msg' && e.ev === 'msg' && (e.type === 'stage' || e.type === 'ready'))
    const lastStage = stages.at(-1)
    if (lastStage && lastStage.type === 'stage' && Date.now() - start - lastStage.t > 10_000 && snapped < 2) {
      snapped++
      add('snap', { stage: lastStage.stage, threads: browserThreads() })
      for (const w of page.workers()) {
        const asked = Date.now()
        Promise.race([w.evaluate(() => ((self as any).__probe ?? []).slice(-15)), new Promise((r) => setTimeout(() => r('no answer in 5 s'), 5000))]).then(
          (r) => add('snapworker', { url: short(w.url()), ms: Date.now() - asked, r }),
          (e) => add('snapworker', { url: short(w.url()), e: String(e).slice(0, 200) }),
        )
      }
    }
  }, 3000)
  timer.unref()
  page.once('close', () => clearInterval(timer))
  ;(add as any).timer = timer
  return { log, add }
}

/** One line for every test, and everything when the test failed or a load was slow. */
export async function endProbe(probe: Probe, page: Page, testInfo: TestInfo, slowMs: number): Promise<void> {
  clearInterval(((probe.add as any).timer as NodeJS.Timeout) ?? undefined)
  current = null
  const msgs = probe.log.filter((e) => e.k === 'msg' && e.ev === 'msg' && e.type === 'stage') as Ev[]
  const created = probe.log.filter((e) => e.k === 'msg' && e.ev === 'new')
  const ready = probe.log.filter((e) => e.k === 'msg' && e.ev === 'msg' && e.type === 'ready')
  const loads = created.map((c) => {
    const id = c.id
    const st = (s: string) => msgs.find((m) => m.id === id && m.stage === s)?.t
    const r = ready.find((m) => m.id === id)?.t
    const runtime = st('runtime')
    const packages = st('packages')
    const library = st('library')
    const d = (a?: number, b?: number) => (a !== undefined && b !== undefined ? ((b - a) / 1000).toFixed(1) : '-')
    return `w${id}[runtime=${d(runtime, packages)} packages=${d(packages, library)} library=${d(library, r)}]`
  })
  const wasm = probe.log.filter((e) => e.k === 'wconsole' && /wasm-.*-end/.test(String(e.text)))
  const wasmMax = Math.max(0, ...wasm.map((e) => Number(/ (\d+)ms$/.exec(String(e.text))?.[1] ?? 0)))
  const gaps = probe.log.filter((e) => e.k === 'wconsole' && / gap /.test(String(e.text)))
  const gapMax = Math.max(0, ...gaps.map((e) => Number(/gap (\d+)ms/.exec(String(e.text))?.[1] ?? 0)))
  const slowest = Math.max(
    0,
    ...created.map((c) => {
      const p = msgs.find((m) => m.id === c.id && m.stage === 'packages')?.t
      const l = msgs.find((m) => m.id === c.id && m.stage === 'library')?.t
      return p === undefined ? 0 : (l ?? probe.log.at(-1)!.t) - p
    }),
  )
  const failed = testInfo.status !== testInfo.expectedStatus
  console.log(
    `PROBE-SAMPLE ${testInfo.project.name} rep=${testInfo.repeatEachIndex} line=${testInfo.line} status=${testInfo.status} dur=${(testInfo.duration / 1000).toFixed(1)} ${loads.join(' ')} wasmN=${wasm.length} wasmMaxMs=${wasmMax} gapMaxMs=${gapMax}`,
  )
  if (!failed && slowest < slowMs) return
  // Whatever the worker kept, if its thread still answers.
  for (const w of page.isClosed() ? [] : page.workers()) {
    const kept = await Promise.race([w.evaluate(() => ((self as any).__probe ?? []) as string[]), new Promise<string>((r) => setTimeout(() => r('worker did not answer in 5 s'), 5000))]).catch(
      (e) => String(e),
    )
    probe.add('workerkept', { url: short(w.url()), kept })
  }
  probe.add('final', machine())
  const path = testInfo.outputPath('probe.json')
  writeFileSync(path, JSON.stringify(probe.log, null, 1))
  console.log(`PROBE-DUMP ${failed ? 'FAILED' : 'SLOW'} ${testInfo.title} rep=${testInfo.repeatEachIndex} -> ${path}`)
  for (const e of probe.log) {
    if (e.k === 'machine' || e.k === 'req' || e.k === 'reqdone') continue
    console.log(`PROBE ${JSON.stringify(e)}`)
  }
  // Requests with no end, and route calls with no fulfilment.
  const open = new Map<string, number>()
  for (const e of probe.log) {
    if (e.k === 'req') open.set(String(e.url), (open.get(String(e.url)) ?? 0) + 1)
    if (e.k === 'reqdone' || e.k === 'reqfail') open.set(String(e.url), (open.get(String(e.url)) ?? 0) - 1)
  }
  console.log(`PROBE-OPEN-REQUESTS ${JSON.stringify([...open].filter(([, n]) => n > 0))}`)
  const routes = probe.log.filter((e) => e.k.startsWith('route'))
  console.log(`PROBE-ROUTES ${JSON.stringify(routes.map((e) => [e.t, e.k, e.url, e.ms]))}`)
  console.log(`PROBE-MACHINE-SAMPLES ${JSON.stringify(probe.log.filter((e) => e.k === 'machine' || e.k === 'final').slice(-12))}`)
}
