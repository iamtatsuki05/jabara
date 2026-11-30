import type { BenchReport } from '../bench'
import { isCodeError, isFatal, restartsRuntime, type DemoError } from './errors'
import type { LoadStage, RunStats } from './protocol'

export interface Outcome {
  report: BenchReport
  stats: RunStats
  /** What was compared, for the line above the results. */
  label: string
}

/** The steps the page lists under its button: the three of the load, then the two of a run. */
export type Step = LoadStage | 'read' | 'compare'
export const STEPS: readonly Step[] = ['runtime', 'packages', 'library', 'read', 'compare']

/**
 * What the runtime and the last run are doing. Each state names everything the page shows. A load started by a press
 * of Run goes straight into the run the visitor asked for when it ends. A load that restarts the runtime after the
 * time limit stopped the visitor's code (`after`) ends in that error instead, and runs nothing.
 */
export type State =
  | { kind: 'idle' }
  | { kind: 'loading'; stage: LoadStage; after: Failure | null }
  | { kind: 'ready'; last: Last }
  /**
   * `total` is 0 until the worker has read the input and starts the first codec. `defining` is true while the
   * visitor's code runs to register its codecs, between the read and the first codec.
   */
  | { kind: 'running'; done: number; total: number; codec: string; defining: boolean }
  | { kind: 'broken'; error: DemoError; at: Step }

/** How the last run ended. A run error leaves the runtime usable, so the state after it is ready, not broken. */
export type Last = { kind: 'outcome'; outcome: Outcome } | Failure
export type Failure = { kind: 'error'; error: DemoError; at: Step }

export type Event =
  /** The visitor pressed Run. */
  | { type: 'press' }
  | { type: 'stage'; stage: LoadStage }
  | { type: 'ready' }
  | { type: 'progress'; done: number; total: number; codec: string }
  | { type: 'defining' }
  /** The visitor's code registered its codecs; the worker may still download the earlier checkpoint before them. */
  | { type: 'defined' }
  | { type: 'result'; outcome: Outcome }
  | { type: 'error'; error: DemoError }

/** What the page must do after a transition: start the runtime, start a run, or tell the visitor a run is under way. */
export type Effect = 'load' | 'run' | 'busy' | null

export const initial: State = { kind: 'idle' }

const running: State = { kind: 'running', done: 0, total: 0, codec: '', defining: false }

/** The step a state is on, for an error that arrives in it. */
function stepOf(state: State): Step {
  if (state.kind === 'loading') return state.stage
  if (state.kind === 'running') return state.total === 0 && !state.defining ? 'read' : 'compare'
  return 'runtime'
}

/** The next state and its effect. An event that does not fit the current state changes nothing, so a late message is harmless. */
export function step(state: State, event: Event): { state: State; effect: Effect } {
  const stay = { state, effect: null }
  switch (event.type) {
    case 'press':
      if (state.kind === 'idle' || state.kind === 'broken') return { state: { kind: 'loading', stage: 'runtime', after: null }, effect: 'load' }
      if (state.kind === 'ready') return { state: running, effect: 'run' }
      return { state, effect: 'busy' }
    case 'stage':
      return state.kind === 'loading' ? { state: { ...state, stage: event.stage }, effect: null } : stay
    case 'ready':
      if (state.kind !== 'loading') return stay
      return state.after ? { state: { kind: 'ready', last: state.after }, effect: null } : { state: running, effect: 'run' }
    case 'defining':
    case 'defined':
      return state.kind === 'running' ? { state: { ...state, defining: event.type === 'defining' }, effect: null } : stay
    case 'progress':
      return state.kind === 'running'
        ? { state: { kind: 'running', done: event.done, total: event.total, codec: event.codec, defining: false }, effect: null }
        : stay
    case 'result':
      return state.kind === 'running'
        ? { state: { kind: 'ready', last: { kind: 'outcome', outcome: event.outcome } }, effect: null }
        : stay
    case 'error': {
      if (state.kind === 'idle' || state.kind === 'broken') return stay
      // A fatal error ends the runtime, after a run as well, so a worker that dies while a result is shown is reported then.
      if (isFatal(event.error)) return { state: { kind: 'broken', error: event.error, at: stepOf(state) }, effect: null }
      if (state.kind !== 'running') return stay
      // The visitor's code fails in the step that compares the codecs, whichever part of it was running.
      const last: Failure = { kind: 'error', error: event.error, at: isCodeError(event.error) ? 'compare' : stepOf(state) }
      return restartsRuntime(event.error)
        ? { state: { kind: 'loading', stage: 'runtime', after: last }, effect: 'load' }
        : { state: { kind: 'ready', last }, effect: null }
    }
  }
}

export type StepStatus = 'pending' | 'active' | 'done' | 'failed'

/** The status of each step in a state: what the list under the button shows. */
export function progress(state: State): Record<Step, StepStatus> {
  const at = (current: Step, failed = false): Record<Step, StepStatus> => {
    const i = STEPS.indexOf(current)
    return Object.fromEntries(STEPS.map((s, j) => [s, j < i ? 'done' : j > i ? 'pending' : failed ? 'failed' : 'active'])) as Record<Step, StepStatus>
  }
  switch (state.kind) {
    case 'idle':
      return Object.fromEntries(STEPS.map((s) => [s, 'pending'])) as Record<Step, StepStatus>
    case 'loading':
      return at(state.stage)
    case 'running':
      return at(stepOf(state))
    case 'broken':
      return at(state.at, true)
    case 'ready':
      if (state.last.kind === 'error') return at(state.last.at, true)
      return Object.fromEntries(STEPS.map((s) => [s, 'done'])) as Record<Step, StepStatus>
  }
}
