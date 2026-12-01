import { parseBench, type BenchReport } from '../bench'
import { fmtBytes, fmtSeconds, fmtSpin, renderReport } from '../results'
import { codecInfo, codecOrder, groupTitle, roleInfo } from './codecs'
import { CANDIDATES, DOWNLOAD_MB, groupOf, MAX_FILE_BYTES, MAX_TENSOR_VALUES, MIB, PYODIDE_HOST, PYODIDE_PACKAGES, PYODIDE_VERSION, TIMED_TICKS, UNAVAILABLE, type Group } from './config'
import { codeSummary, isCodeError, messageFor, type DemoError } from './errors'
import { Runtime } from './client'
import { download, editor, loadExample, markVisitorRows, renderCodeError } from './custom-codec'
import { EXAMPLE_CODEC } from './example-codec.generated'
import type { CustomCodec } from './protocol'
import { enhanceCode } from '../site'
import { inspect, isError, type Picked } from './safetensors'
import { initial, progress, step, STEPS, type Effect, type Event, type Failure, type Outcome, type State, type Step } from './state'
import { bars, chartedRoles, summarize, type Summary } from './summary'
import { icon, type IconName } from '../icons'
import { apply, chart, code, partsFigure, type RowSpec } from './view'
import { browserRows, deviceRows, type BrowserInfo } from './device'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const busy = (s: State) => s.kind === 'loading' || s.kind === 'running'
/** Write a text only when it changed, so that a live region does not announce the same words again on every render. */
const setText = (id: string, text: string) => {
  const node = document.getElementById(id)!
  if (node.textContent !== text) node.textContent = text
}

export interface Preset {
  id: string
  title: string
  file: string
  step: number
  loss: number
  bytes: number
  parameters: number
}

export interface Manifest {
  run: { model: string; optimizer: string; data: string; seed: number; script: string; torch: string }
  presets: Preset[]
}

type OwnFile = { kind: 'file'; picked: Picked | null; file: File | null }
type Selection = { kind: 'preset'; preset: Preset } | OwnFile

const mib = (bytes: number) => `${(bytes / MIB).toFixed(1)} MiB`
/** A clock tick in seconds, as milliseconds or microseconds. */
const fmtTick = (s: number) => (s >= 1e-3 ? `${+(s * 1e3).toFixed(1)} ms` : `${+(s * 1e6).toFixed(0)} µs`)

const STEP_TEXT: Record<Step, string> = {
  runtime: `Download the Python runtime, Pyodide ${PYODIDE_VERSION}, from ${PYODIDE_HOST}`,
  packages: `Download ${PYODIDE_PACKAGES.filter((p) => p !== 'micropip').join(', ')}`,
  library: 'Install Jabara from this site',
  read: 'Download the checkpoint',
  compare: 'Encode, decode, and check each codec',
}

const GROUPS: Group[] = ['lossless', 'delta', 'lossy', 'unavailable']

/**
 * The rows of the demo's environment table: what the browser and the runtime report truthfully. The load average,
 * the CPU count, and the processor name are left out, because the WebAssembly build cannot see them.
 */
export function environmentRows(
  e: BenchReport['environment'],
  browser: BrowserInfo,
  timerResolution: number,
): [string, string][] {
  return [
    ['Browser (user agent)', browser.userAgent],
    ...browserRows(browser),
    ['Pyodide', PYODIDE_VERSION],
    ['Python', e.python],
    ['jabara', e.jabara],
    ['numpy', e.numpy],
    ['zstandard', e.zstandard],
    ['Optional packages', Object.entries(e.optional_packages).map(([k, v]) => `${k} ${v}`).join(', ') || 'none loaded'],
    ['Threads', String(e.threads)],
    ['Repeats', String(e.repeats)],
    ['Warm-up passes', String(e.warmup_passes)],
    ['Busy spin before each timed pass', fmtSpin(e.spin_seconds)],
    ['Chunk size', mib(e.chunk_size)],
    ['Clock tick, measured before the run', fmtTick(timerResolution)],
  ]
}

/** The earlier step of the same run, if the preset has one: the base for the delta codecs. */
export function baseOf(manifest: Manifest, preset: Preset): Preset | null {
  const earlier = manifest.presets.filter((p) => p.step < preset.step)
  return earlier.length ? earlier.reduce((a, b) => (a.step > b.step ? a : b)) : null
}

/** The line under the button: what pressing it downloads and reads, before anything is downloaded. */
export function consentText(loaded: boolean, selection: Selection, base: Preset | null, usesBase: boolean, withCode = false): string {
  const runtime = loaded
    ? 'The library is loaded.'
    : `Downloads about ${DOWNLOAD_MB} MB the first time: the Python runtime and its packages from ${PYODIDE_HOST}, then Jabara from this site.`
  const code = withCode ? ' Your code runs on this device too.' : ''
  if (selection.kind === 'preset') {
    const earlier = !base ? '' : usesBase ? ` and its base, the earlier checkpoint (${mib(base.bytes)})` : withCode ? `, and the earlier checkpoint (${mib(base.bytes)}), if your codec reads it` : ''
    return `${runtime} Then the checkpoint (${mib(selection.preset.bytes)})${earlier}.${code} Nothing is uploaded.`
  }
  if (!selection.picked) return `${runtime} Choose a .safetensors file first, under "Your own file". Nothing is uploaded.`
  return `${runtime} Your file, ${fmtBytes(selection.picked.size)}, is read on this device and is not uploaded.${code}`
}

/** The error the last run ended in, also while the runtime starts again after the time limit, or null. */
function lastError(s: State): Failure | null {
  if (s.kind === 'ready' && s.last.kind === 'error') return s.last
  if (s.kind === 'loading' && s.after) return s.after
  return null
}

/** The device block beside the result: what the browser reports, and the runtime once a run has finished. */
function renderDevice(e: BenchReport['environment'] | null): void {
  $('device-list').replaceChildren(
    ...deviceRows(e, navigator).flatMap(([label, value]) => {
      const dt = document.createElement('dt')
      const dd = document.createElement('dd')
      dt.textContent = label
      dd.textContent = value
      return [dt, dd]
    }),
  )
}

export async function init(): Promise<void> {
  // Opened from a file, the inline script of the page explains what to do instead; nothing here can work.
  if (location.protocol === 'file:') return
  renderDevice(null)
  const here = new URL('./', location.href).href
  let state: State = initial
  let manifest: Manifest = { run: { model: '', optimizer: '', data: '', seed: 0, script: '', torch: '' }, presets: [] }
  /** The visitor's own file, kept while a preset is selected so that going back to "Your own file" finds it again. */
  let own: OwnFile = { kind: 'file', picked: null, file: null }
  let selection: Selection = own
  /** A problem with the visitor's choice, found before anything ran. Cleared by the next change or press. */
  let notice: DemoError | null = null
  /** A short status that replaces the usual one until the state changes, such as a press while a run is under way. */
  let aside = ''
  let label = ''
  /**
   * Whether the library was loaded when the visitor last pressed Run. The line under the button follows this, not the
   * live state, so that it changes on a press and never mid-run or when the result arrives, which would move the page.
   */
  let loadedAtPress = false
  /**
   * The codecs and the base step of the run under way, for its progress rows and its chart headings, and the codecs
   * the visitor's code registered in it, which join `codecs` when the worker reports them.
   */
  let running: { codecs: string[]; base: number | null; mine: Map<string, CustomCodec> } = { codecs: [], base: null, mine: new Map() }
  /** The codecs the visitor wants, kept while an input makes some of them unusable, such as the delta codecs for a file. */
  const wanted = new Set(CANDIDATES.filter((c) => c.group !== 'unavailable').map((c) => c.id))
  let shown: { outcome: Outcome; summary: Summary } | null = null
  let view: string | null = null
  let skeletonKey = ''

  const runtime = new Runtime({
    stage: (stage) => dispatch({ type: 'stage', stage }),
    ready: () => dispatch({ type: 'ready' }),
    progress: (done, total, codec) => dispatch({ type: 'progress', done, total, codec }),
    defining: () => dispatch({ type: 'defining' }),
    defined: (codecs) => {
      running.mine = new Map(codecs.map((c) => [c.id, c]))
      running.codecs = [...running.codecs, ...running.mine.keys()]
      if (codecs.some((c) => c.needsBase)) running.base = baseFor(selection)?.step ?? null
      dispatch({ type: 'defined' })
    },
    result: (report, stats) => {
      try {
        dispatch({ type: 'result', outcome: { report: parseBench(report), stats, label } })
      } catch (e) {
        dispatch({ type: 'error', error: { code: 'run-failed', detail: e instanceof Error ? e.message : String(e) } })
      }
    },
    error: (error) => dispatch({ type: 'error', error }),
  })

  function dispatch(event: Event): void {
    const before = state
    const next = step(state, event)
    state = next.state
    // A short notice outlives the progress messages of a run and goes when the run ends.
    if (next.state.kind !== before.kind) aside = ''
    perform(next.effect)
    render()
    moveFocus(before, state)
  }

  function perform(effect: Effect): void {
    if (effect === 'load') runtime.load(here)
    else if (effect === 'run') void startRun()
    else if (effect === 'busy')
      aside =
        state.kind === 'loading'
          ? state.after
            ? 'The runtime is starting again after the time limit. Press the button again when it is ready.'
            : 'The library is still loading. The run starts by itself when it is ready.'
          : 'A run is already under way. The button works again when it ends.'
  }

  /** Put keyboard focus where the next step is when a run ends, so that it never falls to the page body. */
  function moveFocus(before: State, after: State): void {
    // Not from ready: a worker that dies while the visitor reads a result must not pull focus away.
    if (after.kind === 'broken' && busy(before)) $('run').focus()
    else if (before.kind === 'running' && after.kind === 'ready' && after.last.kind === 'outcome') $('h-results').focus()
  }

  const groupOfId = (id: string): Group => {
    const mine = running.mine.get(id)
    if (mine) return groupOf({ ...mine, id })
    return CANDIDATES.find((c) => c.id === id)?.group ?? 'lossless'
  }
  const codeArea = $<HTMLTextAreaElement>('code')
  const codeOn = $<HTMLInputElement>('code-on')
  // A browser that restores a form after a reload would tick it again; the box starts unticked on every visit.
  codeOn.checked = false
  const gutter = editor(codeArea, $('code-gutter'), $('code-lines'), EXAMPLE_CODEC)
  /** The ticked codecs in the order the chart lists them, which is also the order they run in. */
  const chosenCodecs = () =>
    // Locked boxes, not disabled ones: during a load every box is disabled, and the run after it still needs the choice.
    [...document.querySelectorAll<HTMLInputElement>('#candidates input:checked')]
      .filter((i) => !isLocked(i))
      .map((i) => i.value)
      .sort((a, b) => GROUPS.indexOf(groupOfId(a)) - GROUPS.indexOf(groupOfId(b)) || codecOrder(a) - codecOrder(b))
  const baseFor = (s: Selection) => (s.kind === 'preset' ? baseOf(manifest, s.preset) : null)
  const usesBase = (codecs: string[]) => codecs.some((c) => CANDIDATES.find((x) => x.id === c)?.group === 'delta')

  /** Why the current choice cannot run, or null when it can. */
  function problemWithChoice(): DemoError | null {
    if (selection.kind === 'file' && !selection.picked) return { code: manifest.presets.length ? 'no-file' : 'no-presets', detail: '' }
    if (chosenCodecs().length === 0 && !codeOn.checked) return { code: 'no-codec', detail: '' }
    return null
  }

  async function startRun(): Promise<void> {
    const codecs = chosenCodecs()
    const problem = problemWithChoice()
    if (problem) return dispatch({ type: 'error', error: problem })
    const code = codeOn.checked ? codeArea.value : null
    const base = usesBase(codecs) ? baseFor(selection) : null
    running = { codecs, base: base?.step ?? null, mine: new Map() }
    // The visitor's codec may read the earlier checkpoint; the worker downloads it only if one does.
    const offered = code !== null ? baseFor(selection) : base
    if (selection.kind === 'preset') {
      label = selection.preset.title
      render()
      runtime.run({ kind: 'preset', url: new URL(`presets/${selection.preset.file}`, here).href }, offered ? new URL(`presets/${offered.file}`, here).href : null, codecs, code)
      return
    }
    const { picked, file } = selection
    label = picked!.name
    render()
    let buffer: ArrayBuffer
    try {
      buffer = await file!.arrayBuffer()
    } catch (e) {
      // The read failed in this page before anything reached the worker, so the runtime stays loaded and ready.
      return dispatch({ type: 'error', error: { code: 'unreadable-file', detail: e instanceof Error ? `${e.name}: ${e.message}` : String(e) } })
    }
    runtime.run({ kind: 'file', buffer, roles: picked!.roles }, null, codecs, code)
  }

  function press(): void {
    if (state.kind === 'idle' || state.kind === 'ready' || state.kind === 'broken') {
      notice = problemWithChoice()
      if (notice) {
        render()
        const advanced = $<HTMLDetailsElement>('advanced')
        advanced.open = true
        if (notice.code === 'no-codec') document.querySelector<HTMLInputElement>('#candidates input:not(:disabled)')?.focus()
        else $('file').focus()
        return
      }
    }
    loadedAtPress = state.kind === 'ready' || state.kind === 'running'
    dispatch({ type: 'press' })
  }

  function renderInputs(): void {
    const box = $('inputs')
    box.replaceChildren(box.querySelector('legend')!)
    const options: [string, string, string][] = [
      ...[...manifest.presets].reverse().map((p): [string, string, string] => [p.id, p.title, `${p.parameters.toLocaleString('en')} parameters, after step ${p.step}, ${mib(p.bytes)}`]),
      ['file', 'Your own file', 'a .safetensors file, read on this device'],
    ]
    for (const [id, title, note] of options) {
      const option = document.createElement('label')
      option.className = 'choice card'
      const input = document.createElement('input')
      input.type = 'radio'
      input.name = 'input'
      input.value = id
      input.checked = id === 'file' ? selection.kind === 'file' : selection.kind === 'preset' && selection.preset.id === id
      input.onchange = () => {
        $('file-error').textContent = ''
        notice = null
        selection = id === 'file' ? own : { kind: 'preset', preset: manifest.presets.find((p) => p.id === id)! }
        renderCandidates()
        render()
      }
      const text = document.createElement('span')
      text.append(Object.assign(document.createElement('strong'), { textContent: title }), document.createElement('br'))
      text.append(Object.assign(document.createElement('small'), { textContent: note }))
      option.append(input, text)
      box.append(option)
    }
  }

  function renderNotes(): void {
    const preset = selection.kind === 'preset' ? selection.preset : null
    const r = manifest.run
    $('preset-note').textContent = preset
      ? `A ${r.model}, ${preset.parameters.toLocaleString('en')} parameters, trained with ${r.optimizer} on ${r.data}, seed ${r.seed}. ` +
        `Saved as a Jabara archive after step ${preset.step} (loss ${preset.loss}), so each tensor keeps its role: weights, Adam first and second moments, and the step counters. ` +
        `Generated by ${r.script} and committed to the repository.`
      : ''
    $('file-hint').textContent =
      selection.kind === 'file' && selection.picked
        ? `${selection.picked.name}, ${fmtBytes(selection.picked.size)}, ${Object.keys(selection.picked.roles).length} tensors. Roles come from the names: a tensor whose last name part is exp_avg, exp_avg_sq, max_exp_avg_sq, momentum_buffer, or step gets the role OptimizerSchema gives it. Every other tensor is a weight.`
        : ''
  }

  function renderCandidates(): void {
    const base = baseFor(selection)
    const box = $('candidates')
    box.replaceChildren()
    for (const group of GROUPS) {
      const members = CANDIDATES.filter((c) => c.group === group).sort((a, b) => codecOrder(a.id) - codecOrder(b.id))
      if (!members.length) continue
      const set = document.createElement('fieldset')
      set.className = 'choices codec-set'
      const legend = document.createElement('legend')
      const { title, note } = groupTitle(group, base?.step ?? null)
      legend.append(title, ' ', Object.assign(document.createElement('small'), { textContent: note }))
      set.append(legend)
      for (const c of members) {
        const option = document.createElement('label')
        option.className = 'choice'
        const input = document.createElement('input')
        input.type = 'checkbox'
        input.value = c.id
        const note =
          group === 'unavailable'
            ? UNAVAILABLE[c.id]
            : group === 'delta' && base === null
              ? withBaseNote()
              : codecInfo(c.id).blurb
        input.disabled = isLocked(input)
        input.checked = !input.disabled && wanted.has(c.id)
        input.onchange = () => {
          if (input.checked) wanted.add(c.id)
          else wanted.delete(c.id)
          notice = null
          render()
        }
        const text = document.createElement('span')
        text.append(Object.assign(document.createElement('strong'), { textContent: codecInfo(c.id).label }), ' ', code(c.id))
        if (note) text.append(Object.assign(document.createElement('small'), { textContent: note }))
        option.append(input, text)
        set.append(option)
      }
      box.append(set)
    }
  }

  function renderSteps(): void {
    const status = progress(state)
    const list = $('steps')
    if (!list.childElementCount) {
      for (const s of STEPS) {
        const li = document.createElement('li')
        li.dataset.step = s
        const dot = Object.assign(document.createElement('span'), { className: 'dot' })
        dot.append(icon('check'), icon('cross'))
        li.append(dot, Object.assign(document.createElement('span'), { className: 'text' }))
        list.append(li)
      }
    }
    for (const li of list.querySelectorAll<HTMLElement>('li')) {
      const s = li.dataset.step as Step
      li.dataset.status = status[s]
      let text = STEP_TEXT[s]
      if (s === 'read' && selection.kind === 'file') text = 'Read your file'
      if (s === 'compare' && state.kind === 'running' && state.defining) text += ': running your code'
      if (s === 'compare' && state.kind === 'running' && state.total > 0) {
        text += `: ${Math.min(state.done + 1, state.total)} of ${state.total}, ${codecInfo(state.codec).label}`
      }
      li.querySelector('.text')!.textContent = text
      li.setAttribute('aria-current', status[s] === 'active' ? 'step' : 'false')
    }
  }

  function statusText(s: State): string {
    if (aside) return aside
    switch (s.kind) {
      case 'idle':
        return ''
      case 'loading':
        return s.after ? `Your code was stopped. Starting the runtime again: ${STEP_TEXT[s.stage].toLowerCase()}…` : `${STEP_TEXT[s.stage]}…`
      case 'running':
        if (s.defining) return 'Running your code to register its codecs…'
        return s.total === 0
          ? `${selection.kind === 'file' ? 'Reading your file' : 'Downloading and reading the checkpoint'}…`
          : `Comparing codecs: ${Math.min(s.done + 1, s.total)} of ${s.total}, ${codecInfo(s.codec).label}.`
      case 'ready':
        return s.last.kind === 'outcome' ? 'Done. The result is below.' : 'The run did not finish. The message is below.'
      case 'broken':
        return 'Stopped. The message is below.'
    }
  }

  function renderProblem(): void {
    const code = lastError(state)?.error ?? null
    const error = notice ?? (state.kind === 'broken' ? state.error : code)
    renderCodeError($('code-error'), code && isCodeError(code) ? code : null)
    gutter.mark(code && isCodeError(code) ? (code.line ?? null) : null)
    $('problem').hidden = error === null
    if (error === null) return
    const m = messageFor(error)
    setText('problem-title', m.title)
    // The traceback of the visitor's code is under the editor, beside the code; here, the line it ends on.
    setText('problem-hint', isCodeError(error) && error.detail ? `${m.hint} The details are under the editor, in "Your own codec".` : m.hint)
    setText('problem-detail', isCodeError(error) ? codeSummary(error) : error.detail)
  }

  /** The rows the chart shows before a result: the codecs that will run, or are running, with their progress. */
  function renderSkeleton(): void {
    const codecs = state.kind === 'running' ? running.codecs : chosenCodecs()
    const base = state.kind === 'running' ? running.base : (baseFor(selection)?.step ?? null)
    const key = `${state.kind}|${codecs.join(',')}|${base}`
    if (key !== skeletonKey) {
      skeletonKey = key
      const specs: RowSpec[] = codecs.map((id) => ({ candidate: id, group: groupOfId(id), result: null }))
      $('chart').replaceChildren(chart(specs, [], base))
      markVisitorRows($('chart'), new Set(running.mine.keys()))
      $('chart').classList.remove('animate')
      $('parts').replaceChildren(partsFigure(null))
      view = null
      renderViewSwitch(null)
      clearOutcome()
    }
    // During a run, each row says whether its codec waits, runs, or is done.
    for (const li of $('chart').querySelectorAll<HTMLElement>('li')) {
      const i = codecs.indexOf(li.dataset.candidate!)
      const phase = state.kind !== 'running' || state.total === 0 ? (state.kind === 'running' ? 'queued' : 'idle') : i < state.done ? 'coded' : i === state.done ? 'active' : 'queued'
      li.dataset.phase = phase
      const chipText = { idle: 'Not run yet', queued: 'Waiting', active: 'Running…', coded: 'Coded' }[phase]
      li.querySelector('.chip')!.textContent = chipText
    }
    const n = codecs.length
    $('chart-caption').textContent = n
      ? `The ${n} codec${n > 1 ? 's' : ''} to compare. Each bar will show the bytes the codec stores, against the checkpoint's raw size.`
      : 'No codec is ticked.'
  }

  function renderVerdict(): void {
    const v = $('verdict')
    const set = (s: string, title: string, text: string) => {
      v.dataset.state = s
      const mark: IconName | null = s === 'pass' ? 'check' : s === 'fail' || s === 'error' ? 'cross' : s === 'lossy' ? 'warning' : null
      v.querySelector('.verdict-icon')!.replaceChildren(...(mark ? [icon(mark)] : []))
      $('verdict-title').textContent = title
      $('verdict-text').textContent = text
    }
    if (shown) {
      const codecs = shown.summary.codecs
      const lossless = codecs.filter((c) => c.group !== 'lossy')
      const bad = codecs.filter((c) => c.verdict.kind === 'mismatch' || c.verdict.kind === 'failed')
      const changed = codecs.filter((c) => c.verdict.kind === 'changed')
      const lossyNote = changed.length
        ? ` ${changed.length} lossy codec${changed.length > 1 ? 's' : ''} changed values; ${changed.length > 1 ? 'each row shows its' : 'its row shows the'} largest error.`
        : ''
      if (bad.length) {
        set('fail', `${bad.length} codec${bad.length > 1 ? 's' : ''} did not give back the original`, `${bad.map((c) => codecInfo(c.candidate).label).join(', ')}: see the row and the table below.${lossyNote}`)
      } else if (lossless.length) {
        set(
          'pass',
          lossless.length > 1 ? `All ${lossless.length} lossless codecs gave back the original, bit for bit` : 'The lossless codec gave back the original, bit for bit',
          `Each one encoded the tensors, decoded them again in this browser, and the result matched the original byte for byte.${lossyNote}`,
        )
      } else {
        set('lossy', 'No lossless codec was run', changed.length ? lossyNote.trim() : 'The lossy codecs changed no value of this input.')
      }
      return
    }
    // Before busy: after the time limit the runtime loads again, and the run it stopped has no result.
    if (state.kind === 'broken' || lastError(state)) {
      set('error', 'No result', 'The run did not finish; the message above says why and what to do.')
    } else if (busy(state)) {
      set('checking', 'Checking…', 'Each codec encodes the tensors and decodes them again, and the library compares the result with the original bytes.')
    } else {
      set('waiting', 'Not run yet', 'When the run ends, this says whether each lossless codec gave back exactly the original bytes.')
    }
  }

  function renderOutcome(outcome: Outcome): void {
    const summary = summarize(outcome.report)
    shown = { outcome, summary }
    skeletonKey = ''
    const roles = summary.roles.map((r) => r.role)
    const specs: RowSpec[] = summary.codecs.map((c) => ({ candidate: c.candidate, group: c.group, result: c }))
    const root = chart(specs, roles, running.base)
    markVisitorRows(root, new Set(running.mine.keys()))
    const box = $('chart')
    box.replaceChildren(root)
    box.classList.add('animate')
    $('parts').replaceChildren(partsFigure(summary))
    view = null
    renderViewSwitch(summary)
    // Insert the bars at zero, then size them on the next frame so that each grows to its value.
    requestAnimationFrame(() => requestAnimationFrame(() => applyView()))
    $('result-line').textContent = `${outcome.label}: ${fmtBytes(summary.raw)} of tensors in ${summary.roles.length} role${summary.roles.length > 1 ? 's' : ''}. Sizes computed by Jabara in this browser.`
    const kb = outcome.stats
    $('outcome-summary').textContent = `${outcome.label}: ${mib(kb.rawBytes)} of tensors. The WebAssembly heap grew to ${mib(kb.heapBytes)}.`
    const tick = kb.timerResolution
    renderReport(outcome.report, { timing: { resolution: tick, shortest: TIMED_TICKS * tick }, environment: environmentRows(outcome.report.environment, navigator, tick) })
    renderDevice(outcome.report.environment)
    $('results').dataset.report = JSON.stringify(outcome.report.rows)
    const e = outcome.report.environment
    $('throughput-note').textContent =
      `Throughput is in MB/s of raw data, where 1 MB is 10^6 bytes, as jabara bench reports it. Sizes are in KiB and MiB, powers of 1024 bytes. The best time is beside it. Each value is the best of ${e.repeats} repeat${e.repeats === 1 ? '' : 's'}; the line under it runs from the slowest repeat to the best. Each chart is scaled to the codecs of its role. ` +
      `The clock of this browser ticks every ${fmtTick(tick)}, so a time read off it can be off by one tick. ` +
      `A cell whose best time is under ${TIMED_TICKS} ticks (${fmtSeconds(TIMED_TICKS * tick, tick)}) says "below timer resolution" instead of a time and a throughput. Sizes and the round-trip column do not depend on the clock.`
    $('env-note').textContent =
      `Each timing is the best of ${e.repeats} repeat${e.repeats === 1 ? '' : 's'} after ${e.warmup_passes} warm-up pass${e.warmup_passes === 1 ? '' : 'es'}, on ${e.threads} thread${e.threads === 1 ? '' : 's'}, which was kept busy for ${fmtSpin(e.spin_seconds)}, untimed, before each timed pass. ` +
      'The browser reports no load average, no processor name, and no processor count that Python can see, so the table leaves them out. ' +
      'The processor count shown is the one the browser gives to pages, which can be lower than the device has.'
  }

  /** The choice of view: the whole checkpoint, or one role large enough to chart. Before a result, only the first. */
  function renderViewSwitch(summary: Summary | null): void {
    const box = $('view')
    box.replaceChildren()
    const roles = summary ? chartedRoles(summary) : []
    // With one role, the whole checkpoint is that role.
    const options: [string, string][] = [['', 'Whole checkpoint'], ...(roles.length > 1 ? roles : []).map((r): [string, string] => [r, roleInfo(r).label])]
    for (const [value, text] of options) {
      const option = document.createElement('label')
      const input = document.createElement('input')
      input.type = 'radio'
      input.name = 'view'
      input.value = value
      input.checked = (view ?? '') === value
      input.disabled = summary === null
      input.onchange = () => {
        view = value || null
        applyView()
      }
      option.append(input, Object.assign(document.createElement('span'), { textContent: text }))
      box.append(option)
    }
  }

  function applyView(): void {
    if (!shown) return
    const s = shown.summary
    apply($('chart'), s, view)
    const raw = bars(s, view).raw
    $('chart-caption').textContent =
      view === null
        ? `Stored size of the whole checkpoint against its raw size, ${fmtBytes(raw)}. Each color is one role; hatched bars changed values.`
        : `Stored size of the ${roleInfo(view).label.toLowerCase()} against their raw size, ${fmtBytes(raw)}.`
  }

  function render(): void {
    const s = state
    renderNotes()
    renderSteps()
    const run = $<HTMLButtonElement>('run')
    run.disabled = false
    // The button stays focusable while its work runs, marked aria-disabled, so that focus stays on it.
    run.setAttribute('aria-disabled', String(busy(s)))
    run.textContent =
      s.kind === 'loading' && s.after
        ? 'Starting again…'
        : busy(s)
        ? 'Running…'
        : s.kind === 'broken'
          ? 'Try again'
          : s.kind === 'ready' && s.last.kind === 'outcome'
            ? 'Run again'
            : 'Run the demo'
    const codecs = s.kind === 'running' ? running.codecs : chosenCodecs()
    // A fatal error stops the runtime, so the next press downloads it again.
    if (s.kind === 'broken') loadedAtPress = false
    $('consent').textContent = consentText(loadedAtPress, selection, baseFor(selection), usesBase(codecs), codeOn.checked)
    const codeRun = $<HTMLButtonElement>('code-run')
    codeRun.disabled = false
    codeRun.setAttribute('aria-disabled', String(busy(s)))
    setText('status', statusText(s))
    renderProblem()
    // The choice is read when the load ends, so it stays fixed from the press to the end of the run.
    document.querySelectorAll<HTMLInputElement>('input[name=input], #file, #code-on').forEach((i) => (i.disabled = busy(s)))
    document.querySelectorAll<HTMLInputElement>('#candidates input').forEach((i) => (i.disabled = busy(s) || isLocked(i)))
    if (s.kind === 'ready' && s.last.kind === 'outcome') {
      if (shown?.outcome !== s.last.outcome) renderOutcome(s.last.outcome)
    } else {
      if (busy(s)) shown = null
      if (!shown) renderSkeleton()
    }
    renderVerdict()
  }

  /** Why the delta codecs are off for this input, naming the checkpoints that have an earlier step to compare against. */
  function withBaseNote(): string {
    const titles = manifest.presets.filter((p) => baseOf(manifest, p)).map((p) => p.title)
    return titles.length ? `needs an earlier checkpoint of the same run; only ${titles.join(', ')} has one` : 'needs an earlier checkpoint of the same run'
  }

  /** Remove what the last result wrote outside the chart, so that no old number sits beside a new run or an error. */
  function clearOutcome(): void {
    for (const id of ['result-line', 'outcome-summary', 'throughput-note', 'env-note', 'caution-text']) $(id).textContent = ''
    $('roles').replaceChildren()
    $('env').replaceChildren()
    $('environment').hidden = true
    $('caution').hidden = true
    delete $('results').dataset.report
  }

  /** A codec the current input cannot use: unavailable in the browser, or a delta codec with no earlier checkpoint. */
  function isLocked(input: HTMLInputElement): boolean {
    const group = CANDIDATES.find((c) => c.id === input.value)?.group
    return group === 'unavailable' || (group === 'delta' && baseFor(selection) === null)
  }

  async function pick(file: File): Promise<void> {
    if (busy(state)) {
      aside = 'Wait for the run to end, then choose the file again.'
      return render()
    }
    $('file-error').textContent = ''
    notice = null
    $<HTMLDetailsElement>('advanced').open = true
    const result = await inspect(file)
    if (isError(result)) {
      own = { kind: 'file', picked: null, file: null }
      const m = messageFor(result)
      $('file-error').textContent = `${m.title} ${m.hint}${result.detail ? ` (${result.detail})` : ''}`
    } else {
      own = { kind: 'file', picked: result, file }
    }
    selection = own
    renderInputs()
    renderCandidates()
    render()
  }

  // The steps and the button render before the checkpoints are listed, so the page is never empty while it starts.
  renderSteps()
  try {
    const response = await fetch(new URL('presets/presets.json', here))
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    manifest = (await response.json()) as Manifest
  } catch (e) {
    notice = { code: 'no-presets', detail: e instanceof Error ? e.message : String(e) }
  }
  if (manifest.presets.length) selection = { kind: 'preset', preset: manifest.presets[manifest.presets.length - 1] }
  // Said before the first press, so that a visitor on such a browser does not wait for a download that cannot work.
  if (!Runtime.supported()) notice = { code: 'unsupported-browser', detail: '' }

  $('run').onclick = press
  // The visitor's code runs only on a press of Run or of this button, never when the page opens.
  $('code-run').onclick = () => {
    // During a run the box is locked with the rest of the choice; the press is then only answered.
    if (!busy(state)) codeOn.checked = true
    press()
  }
  codeOn.onchange = () => {
    notice = null
    render()
  }
  $('code-example').onclick = () => loadExample(codeArea, EXAMPLE_CODEC)
  $('code-download').onclick = () => download(codeArea.value)
  enhanceCode($('code-part'))
  const fileInput = $<HTMLInputElement>('file')
  // A file input fires no `change` for the file it already holds; emptied as its dialog opens, it takes a file fixed on disk again.
  fileInput.onclick = () => (fileInput.value = '')
  fileInput.onchange = () => {
    if (fileInput.files?.[0]) void pick(fileInput.files[0])
  }
  // A file dropped anywhere on the page is taken, so that a drop that misses the box never makes the browser open it.
  const drop = $('drop')
  const hasFiles = (e: DragEvent) => [...(e.dataTransfer?.types ?? [])].includes('Files')
  document.addEventListener('dragover', (e) => {
    if (!hasFiles(e)) return
    e.preventDefault()
    drop.classList.add('over')
  })
  document.addEventListener('dragleave', (e) => {
    if (e.relatedTarget === null) drop.classList.remove('over')
  })
  document.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return
    e.preventDefault()
    drop.classList.remove('over')
    if (e.dataTransfer?.files[0]) void pick(e.dataTransfer.files[0])
  })

  // The tooltip of the chart: the part under the pointer, or the whole bar when its track has keyboard focus.
  const tip = $('tooltip')
  const showTip = (target: HTMLElement, lines: [string, string, number | null][]) => {
    tip.replaceChildren(
      ...lines.map(([value, name, slot]) => {
        const row = document.createElement('div')
        if (slot !== null) row.append(Object.assign(document.createElement('span'), { className: `key role-${slot}` }))
        row.append(Object.assign(document.createElement('strong'), { textContent: value }), ' ', Object.assign(document.createElement('span'), { textContent: name }))
        return row
      }),
    )
    tip.hidden = false
    const card = tip.parentElement!.getBoundingClientRect()
    const r = target.getBoundingClientRect()
    tip.style.left = `${Math.max(0, Math.min(r.left - card.left, card.width - tip.offsetWidth))}px`
    tip.style.top = `${r.bottom - card.top + 6}px`
  }
  const partLines = (li: HTMLElement, only: string | null): [string, string, number | null][] => {
    if (!shown) return []
    const result = shown.summary.codecs.find((c) => c.candidate === li.dataset.candidate)
    if (!result) return []
    const parts = result.parts.filter((p) => only === null || p.role === only)
    return parts.map((p) => [fmtBytes(p.stored, p.raw), `${roleInfo(p.role).label}, ${p.raw > 0 ? ((100 * p.stored) / p.raw).toFixed(1) : 'n/a'}% of ${fmtBytes(p.raw)}`, roleInfo(p.role).slot])
  }
  const chartBox = $('chart')
  chartBox.addEventListener('pointerover', (e) => {
    const seg = (e.target as HTMLElement).closest<HTMLElement>('.seg')
    const li = seg?.closest<HTMLElement>('li')
    if (seg && li) showTip(seg, partLines(li, seg.dataset.role!))
  })
  chartBox.addEventListener('pointerout', (e) => {
    if ((e.target as HTMLElement).closest('.seg')) tip.hidden = true
  })
  chartBox.addEventListener('focusin', (e) => {
    const track = (e.target as HTMLElement).closest<HTMLElement>('.bar-track')
    const li = track?.closest<HTMLElement>('li')
    if (track && li) showTip(track, partLines(li, view))
  })
  chartBox.addEventListener('focusout', () => (tip.hidden = true))
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') tip.hidden = true
  })

  const cap = MAX_TENSOR_VALUES.toLocaleString('en')
  $('drop-note').textContent =
    `Up to ${MAX_FILE_BYTES / MIB} MiB, with at most ${cap} values in any one tensor (${(MAX_TENSOR_VALUES * 4) / MIB} MiB of float32). ` +
    'The page checks the size before it reads the file, and checks the tensors from the header alone. The file stays in this browser and is not uploaded.'
  $('about').textContent =
    `The page calls jabara.bench.compare on the tensors you choose, one codec at a time, inside a Web Worker, with Pyodide ${PYODIDE_VERSION}. The sizes and the bit-exact flag are the library's own and do not depend on the device.`
  $('units').textContent =
    'Sizes are in KiB and MiB, powers of 1024 bytes. The download size beside the button is in MB, and the throughput in the table in MB/s of raw data, where 1 MB is 10^6 bytes, as jabara bench reports it. ' +
    `Browsers round their clocks. The table shows the tick of this browser's clock, measured before the run, and a best time under ${TIMED_TICKS} ticks says "below timer resolution" instead of a time.`
  const limits = [
    `A dropped file may be at most ${MAX_FILE_BYTES / MIB} MiB, with at most ${cap} values in any one tensor. The memory a run takes grows with the largest tensor. ` +
      'Within these limits, the largest WebAssembly heap measured was 574 MiB, for a 64 MiB file of two float64 tensors at the cap, in Chromium, Firefox, and WebKit on a desktop computer. Phones were not measured.',
    `${Object.keys(UNAVAILABLE).join(', ')} is not available: its package has no WebAssembly build, so the library skips it here.`,
    'One thread. The WebAssembly build cannot start a second one, so every run uses a single thread.',
    'Times come from this browser and device and are slower than native code, so compare them only with times from the same browser and device. ' +
      "The codecs of one run take turns on one thread in one process and can change each other's times, so the rows of a run are not independent measurements.",
    'The delta codecs run only on the presets, against the earlier step of the same run.',
  ]
  $('limits').replaceChildren(...limits.map((t) => Object.assign(document.createElement('li'), { textContent: t })))

  renderInputs()
  renderCandidates()
  render()
  // Firefox keeps the file of a file input across a reload; take it, so that the page and the input agree.
  if (fileInput.files?.[0]) void pick(fileInput.files[0])
}
