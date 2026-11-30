/// <reference lib="webworker" />
import compareSource from './demo_compare.py?raw'
import { CANDIDATES, PYODIDE_BASE, PYODIDE_PACKAGES, REPEAT_BELOW_BYTES, REPEATS_SMALL } from './config'
import { classify, type DemoError } from './errors'
import { countingFetch } from './heartbeat'
import type { CustomCodec, Request, Response, Source } from './protocol'

interface PyProxy {
  destroy(): void
  [key: string]: any
}
interface Pyodide {
  loadPackage(names: readonly string[]): Promise<void>
  pyimport(name: string): PyProxy
  runPython(code: string): unknown
  toPy(value: unknown): PyProxy
  FS: { writeFile(path: string, data: Uint8Array | string): void; unlink(path: string): void; mkdirTree(p: string): void }
  _module: { HEAPU8: Uint8Array }
}

const post = (message: Response, transfer: Transferable[] = []) => (self as DedicatedWorkerGlobalScope).postMessage(message, transfer)

let lastAlive = 0
self.fetch = countingFetch(self.fetch.bind(self), () => {
  const now = performance.now()
  if (now - lastAlive < 1000) return
  lastAlive = now
  post({ type: 'alive' })
})

let py: Pyodide

async function init(baseUrl: string): Promise<void> {
  const started = performance.now()
  let step: 'runtime' | 'library' = 'runtime'
  try {
    post({ type: 'stage', stage: 'runtime' })
    const { loadPyodide } = await import(/* @vite-ignore */ `${PYODIDE_BASE}pyodide.mjs`)
    py = await loadPyodide({ indexURL: PYODIDE_BASE })
    post({ type: 'stage', stage: 'packages' })
    await py.loadPackage(PYODIDE_PACKAGES)
    step = 'library'
    post({ type: 'stage', stage: 'library' })
    const wheel = (await (await fetch(new URL('wheel.json', baseUrl))).json()) as { file: string }
    // No dependencies: the packages above are the library's own, and `typed-argument-parser` is only for its command line.
    await py.pyimport('micropip').install.callKwargs(new URL(wheel.file, baseUrl).href, { deps: false })
    py.FS.mkdirTree('/demo')
    py.FS.writeFile('/demo/demo_compare.py', compareSource)
    py.runPython('import sys; sys.path.insert(0, "/demo"); import demo_compare')
    post({ type: 'ready', seconds: (performance.now() - started) / 1000 })
  } catch (e) {
    post({ type: 'error', error: classify(e, step, navigator.onLine) })
  }
}

async function input(source: Source): Promise<Uint8Array> {
  if (source.kind === 'file') return new Uint8Array(source.buffer)
  const response = await fetch(source.url)
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${source.url}`)
  return new Uint8Array(await response.arrayBuffer())
}

/** What `demo_compare.define` and `demo_compare.run_visitor` return, as JSON. */
type Answer<T> = ({ ok: true } & T) | { ok: false; error: DemoError }

async function run(source: Source, baseUrl: string | null, codecs: string[], code: string | null): Promise<void> {
  const started = performance.now()
  let step: 'download' | 'run' = 'download'
  const owned: PyProxy[] = []
  const files: string[] = []
  const put = (path: string, data: Uint8Array) => {
    py.FS.writeFile(path, data)
    files.push(path)
  }
  try {
    put('/tmp/input', await input(source))
    step = 'run'
    const dc = py.pyimport('demo_compare')
    owned.push(dc)
    const records: PyProxy = source.kind === 'preset' ? dc.load_archive('/tmp/input') : dc.load_safetensors('/tmp/input', py.toPy(source.roles))
    owned.push(records)
    // The visitor's code runs after the input is read, so that a step the page shows as done is done.
    let custom: CustomCodec[] = []
    if (code !== null) {
      post({ type: 'defining' })
      const defined = JSON.parse(dc.define(code) as string) as Answer<{ codecs: CustomCodec[] }>
      if (!defined.ok) return post({ type: 'error', error: defined.error })
      custom = defined.codecs
      const needy = custom.filter((c) => c.needsBase).map((c) => c.id)
      if (needy.length && baseUrl === null) return post({ type: 'error', error: { code: 'codec-needs-base', detail: needy.join(', ') } })
      post({ type: 'defined', codecs: custom })
    }
    const mine = new Set(custom.map((c) => c.id))
    const all = [...codecs, ...mine]
    let base: PyProxy | null = null
    if (baseUrl !== null && (custom.some((c) => c.needsBase) || codecs.some((id) => CANDIDATES.find((c) => c.id === id)?.group === 'delta'))) {
      step = 'download'
      put('/tmp/base', await input({ kind: 'preset', url: baseUrl }))
      step = 'run'
      base = dc.load_archive('/tmp/base') as PyProxy
      owned.push(base)
    }
    const rawBytes = Number(dc.raw_bytes(records))
    const repeats = rawBytes <= REPEAT_BELOW_BYTES ? REPEATS_SMALL : 1
    const timerResolution = Number(dc.timer_resolution())
    let report: { rows: unknown[] } | null = null
    for (const [i, codec] of all.entries()) {
      post({ type: 'progress', done: i, total: all.length, codec })
      let one: { rows: unknown[] }
      if (mine.has(codec)) {
        const answer = JSON.parse(dc.run_visitor(records, codec, base ?? undefined, repeats) as string) as Answer<{ report: { rows: unknown[] } }>
        if (!answer.ok) return post({ type: 'error', error: answer.error })
        one = answer.report
      } else {
        const ids = py.toPy([codec])
        one = JSON.parse(dc.run(records, ids, base ?? undefined, repeats) as string) as { rows: unknown[] }
        ids.destroy()
      }
      if (report === null) report = one
      else report.rows.push(...one.rows)
    }
    post({
      type: 'result',
      report,
      stats: { heapBytes: py._module.HEAPU8.length, rawBytes, seconds: (performance.now() - started) / 1000, timerResolution },
    })
  } catch (e) {
    post({ type: 'error', error: classify(e, step, navigator.onLine) })
  } finally {
    owned.forEach((p) => p.destroy())
    files.forEach((f) => py.FS.unlink(f))
  }
}

self.onmessage = (event: MessageEvent<Request>) => {
  const m = event.data
  return m.type === 'init' ? init(m.baseUrl) : run(m.source, m.baseUrl, m.codecs, m.code)
}
