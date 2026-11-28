import type { BenchReport } from '../bench'
import { isFatal, type DemoError } from './errors'
import type { LoadStage, RunStats } from './protocol'

export interface Outcome {
  report: BenchReport
  stats: RunStats
  /** What was compared, for the line above the results. */
  label: string
}

/** What the runtime and the last run are doing. Each state names everything the page shows. */
export type State =
  | { kind: 'idle' }
  | { kind: 'loading'; stage: LoadStage }
  | { kind: 'ready'; loadSeconds: number; outcome: Outcome | null; error: DemoError | null }
  | { kind: 'running'; loadSeconds: number; done: number; total: number; codec: string }
  | { kind: 'broken'; error: DemoError }

export type Event =
  | { type: 'load' }
  | { type: 'stage'; stage: LoadStage }
  | { type: 'ready'; seconds: number }
  | { type: 'run'; total: number }
  | { type: 'progress'; done: number; total: number; codec: string }
  | { type: 'result'; outcome: Outcome }
  | { type: 'error'; error: DemoError }

export const initial: State = { kind: 'idle' }

/** The next state. An event that does not fit the current state is ignored, so a late message changes nothing. */
export function reduce(state: State, event: Event): State {
  switch (event.type) {
    case 'load':
      return state.kind === 'idle' || state.kind === 'broken' ? { kind: 'loading', stage: 'runtime' } : state
    case 'stage':
      return state.kind === 'loading' ? { kind: 'loading', stage: event.stage } : state
    case 'ready':
      return state.kind === 'loading' ? { kind: 'ready', loadSeconds: event.seconds, outcome: null, error: null } : state
    case 'run':
      return state.kind === 'ready'
        ? { kind: 'running', loadSeconds: state.loadSeconds, done: 0, total: event.total, codec: '' }
        : state
    case 'progress':
      return state.kind === 'running' ? { ...state, done: event.done, total: event.total, codec: event.codec } : state
    case 'result':
      return state.kind === 'running'
        ? { kind: 'ready', loadSeconds: state.loadSeconds, outcome: event.outcome, error: null }
        : state
    case 'error':
      if (state.kind !== 'loading' && state.kind !== 'running') return state
      if (isFatal(event.error)) return { kind: 'broken', error: event.error }
      return state.kind === 'running'
        ? { kind: 'ready', loadSeconds: state.loadSeconds, outcome: null, error: event.error }
        : state
  }
}
