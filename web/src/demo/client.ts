import { PYODIDE_VERSION, STALL_SECONDS } from './config'
import type { DemoError } from './errors'
import type { LoadStage, Request, Response, RunStats, Source } from './protocol'

export interface Handlers {
  stage(stage: LoadStage): void
  ready(seconds: number): void
  progress(done: number, total: number, codec: string): void
  result(report: unknown, stats: RunStats): void
  error(error: DemoError): void
}

/** The page's end of the worker. One worker per load; a fatal error ends it so that the next load starts clean. */
export class Runtime {
  private worker: Worker | null = null
  private timer = 0

  constructor(private readonly handlers: Handlers) {}

  /** Whether this browser has what the runtime needs. */
  static supported(): boolean {
    return typeof Worker !== 'undefined' && typeof WebAssembly !== 'undefined'
  }

  load(baseUrl: string): void {
    this.stop()
    if (!Runtime.supported()) return this.handlers.error({ code: 'unsupported-browser', detail: '' })
    if (!navigator.onLine) return this.handlers.error({ code: 'offline', detail: 'navigator.onLine is false' })
    try {
      this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module', name: `pyodide-${PYODIDE_VERSION}` })
    } catch (e) {
      return this.handlers.error({ code: 'unsupported-browser', detail: String(e) })
    }
    this.worker.onmessage = (e: MessageEvent<Response>) => this.receive(e.data)
    // A worker that cannot start, or dies of memory, raises `error` or `messageerror` and posts nothing.
    this.worker.onerror = (e) => this.fail({ code: /memory/i.test(e.message) ? 'out-of-memory' : 'unsupported-browser', detail: e.message })
    this.send({ type: 'init', baseUrl })
  }

  run(source: Source, baseUrl: string | null, codecs: string[]): void {
    this.send({ type: 'run', source, baseUrl, codecs }, source.kind === 'file' ? [source.buffer] : [])
  }

  stop(): void {
    window.clearTimeout(this.timer)
    this.worker?.terminate()
    this.worker = null
  }

  private send(message: Request, transfer: Transferable[] = []): void {
    this.arm()
    this.worker?.postMessage(message, transfer)
  }

  /** Every message restarts the clock, and the worker sends one each second that bytes arrive, so a slow but moving download is not cut off. */
  private arm(): void {
    window.clearTimeout(this.timer)
    this.timer = window.setTimeout(() => this.fail({ code: 'stalled', detail: `no progress for ${STALL_SECONDS} s` }), STALL_SECONDS * 1000)
  }

  private fail(error: DemoError): void {
    this.stop()
    this.handlers.error(error)
  }

  private receive(m: Response): void {
    switch (m.type) {
      case 'alive':
        return this.arm()
      case 'stage':
        this.arm()
        return this.handlers.stage(m.stage)
      case 'progress':
        this.arm()
        return this.handlers.progress(m.done, m.total, m.codec)
      case 'ready':
        window.clearTimeout(this.timer)
        return this.handlers.ready(m.seconds)
      case 'result':
        window.clearTimeout(this.timer)
        return this.handlers.result(m.report, m.stats)
      case 'error':
        window.clearTimeout(this.timer)
        // Any error from a load, or an out-of-memory error from a run, leaves a worker that cannot be trusted.
        if (m.error.code !== 'file-too-large' && !['not-safetensors', 'unsupported-dtype', 'run-failed'].includes(m.error.code)) this.stop()
        return this.handlers.error(m.error)
    }
  }
}
