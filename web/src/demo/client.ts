import { CODE_SECONDS, PYODIDE_VERSION, STALL_SECONDS } from './config'
import { isFatal, type DemoError } from './errors'
import type { CustomCodec, LoadStage, Request, Response, RunStats, Source } from './protocol'

export interface Handlers {
  stage(stage: LoadStage): void
  ready(seconds: number): void
  progress(done: number, total: number, codec: string): void
  defining(): void
  defined(codecs: CustomCodec[]): void
  result(report: unknown, stats: RunStats): void
  error(error: DemoError): void
}

/**
 * The page's end of the worker. One worker per load; a fatal error ends it so that the next load starts clean, and
 * so does the time limit on the visitor's code, which cannot be interrupted any other way.
 */
export class Runtime {
  private worker: Worker | null = null
  private timer = 0
  /** Runs while the visitor's code does: from `defining` to `defined`, and while one of its codecs is compared. */
  private limit = 0
  /** The codecs the visitor's code registered in the run under way. */
  private mine = new Set<string>()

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
    this.worker.onerror = (e) => this.fail({ code: /memory/i.test(e.message ?? '') ? 'out-of-memory' : 'worker-failed', detail: e.message ?? '' })
    this.send({ type: 'init', baseUrl })
  }

  run(source: Source, baseUrl: string | null, codecs: string[], code: string | null): void {
    this.mine.clear()
    this.send({ type: 'run', source, baseUrl, codecs, code }, source.kind === 'file' ? [source.buffer] : [])
  }

  stop(): void {
    window.clearTimeout(this.timer)
    this.timeVisitor(false)
    // Terminating drops the worker's queued messages; detached handlers also ignore any that a browser still delivers.
    if (this.worker) this.worker.onmessage = this.worker.onerror = null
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

  /** Start or stop the clock on the visitor's code. Running past the limit terminates the worker. */
  private timeVisitor(on: boolean): void {
    window.clearTimeout(this.limit)
    if (on) this.limit = window.setTimeout(() => this.fail({ code: 'codec-timeout', detail: '' }), CODE_SECONDS * 1000)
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
        this.timeVisitor(this.mine.has(m.codec))
        return this.handlers.progress(m.done, m.total, m.codec)
      case 'defining':
        this.arm()
        this.timeVisitor(true)
        return this.handlers.defining()
      case 'defined':
        this.arm()
        this.timeVisitor(false)
        this.mine = new Set(m.codecs.map((c) => c.id))
        return this.handlers.defined(m.codecs)
      case 'ready':
        window.clearTimeout(this.timer)
        return this.handlers.ready(m.seconds)
      case 'result':
        window.clearTimeout(this.timer)
        this.timeVisitor(false)
        return this.handlers.result(m.report, m.stats)
      case 'error':
        window.clearTimeout(this.timer)
        this.timeVisitor(false)
        // A fatal error leaves a worker that cannot be trusted; any other leaves it ready for the next run.
        if (isFatal(m.error)) this.stop()
        return this.handlers.error(m.error)
    }
  }
}
