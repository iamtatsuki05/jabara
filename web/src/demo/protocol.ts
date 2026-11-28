import type { DemoError } from './errors'

export type LoadStage = 'runtime' | 'packages' | 'library'

export type Source =
  | { kind: 'preset'; url: string }
  | { kind: 'file'; buffer: ArrayBuffer; roles: Record<string, string> }

export type Request =
  | { type: 'init'; baseUrl: string }
  | { type: 'run'; source: Source; baseUrl: string | null; codecs: string[] }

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
  | { type: 'result'; report: unknown; stats: RunStats }
  | { type: 'error'; error: DemoError }
