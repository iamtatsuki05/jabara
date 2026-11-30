import type { DemoError } from './errors'

export type LoadStage = 'runtime' | 'packages' | 'library'

export type Source =
  | { kind: 'preset'; url: string }
  | { kind: 'file'; buffer: ArrayBuffer; roles: Record<string, string> }

export type Request =
  | { type: 'init'; baseUrl: string }
  /**
   * `baseUrl` is the earlier checkpoint, sent when a ticked codec or the visitor's code may read it; the worker
   * downloads it only when a codec that runs does. `code` is the visitor's Python, or null to run the built-ins alone.
   */
  | { type: 'run'; source: Source; baseUrl: string | null; codecs: string[]; code: string | null }

/** A codec the visitor's code registered, as the library describes it. */
export interface CustomCodec {
  id: string
  lossless: boolean
  needsBase: boolean
}

export interface RunStats {
  /** Size of the wasm heap after the run, in bytes. It only grows, so this is the peak. */
  heapBytes: number
  rawBytes: number
  seconds: number
  /** The tick of the clock the library timed with, in seconds, measured in the worker before the run. */
  timerResolution: number
}

export type Response =
  /** Bytes arrived on a download the worker is waiting for. Sent at most once a second. */
  | { type: 'alive' }
  | { type: 'stage'; stage: LoadStage }
  | { type: 'ready'; seconds: number }
  | { type: 'progress'; done: number; total: number; codec: string }
  /** The worker starts to run the visitor's code, which registers its codecs. */
  | { type: 'defining' }
  | { type: 'defined'; codecs: CustomCodec[] }
  | { type: 'result'; report: unknown; stats: RunStats }
  | { type: 'error'; error: DemoError }
