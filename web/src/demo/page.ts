import { parseBench, type BenchReport } from '../bench'
import { fmtSeconds, fmtSpin, renderReport } from '../results'
import { CANDIDATES, DOWNLOAD_MB, MAX_FILE_BYTES, MAX_TENSOR_VALUES, MIB, PYODIDE_HOST, PYODIDE_PACKAGES, PYODIDE_VERSION, TIMED_TICKS, UNAVAILABLE, type Group } from './config'
import { messageFor, type DemoError } from './errors'
import { Runtime } from './client'
import type { LoadStage } from './protocol'
import { initial, reduce, type Event, type State } from './state'
import { inspect, isError, type Picked } from './safetensors'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T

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

type Selection = { kind: 'preset'; preset: Preset } | { kind: 'file'; picked: Picked | null; file: File | null }

const STAGE_TEXT: Record<LoadStage, string> = {
  runtime: `Downloading the Python runtime, Pyodide ${PYODIDE_VERSION}, from ${PYODIDE_HOST}`,
  packages: `Downloading ${PYODIDE_PACKAGES.filter((p) => p !== 'micropip').join(', ')}`,
  library: 'Installing the Jabara wheel from this site',
}

const GROUPS: [Group, string][] = [
  ['lossless', 'Lossless'],
  ['delta', 'Lossless, as a difference from an earlier checkpoint'],
  ['lossy', 'Lossy: 8-bit quantizers, which change the values'],
  ['unavailable', 'Not available in the browser'],
]

const mib = (bytes: number) => `${(bytes / MIB).toFixed(1)} MiB`
/** A clock tick in seconds, as milliseconds or microseconds. */
const fmtTick = (s: number) => (s >= 1e-3 ? `${+(s * 1e3).toFixed(1)} ms` : `${+(s * 1e6).toFixed(0)} µs`)

/**
 * The rows of the demo's environment table: what the browser and the runtime report truthfully. The load average,
 * the CPU count, and the processor name are left out, because the WebAssembly build cannot see them.
 */
export function environmentRows(
  e: BenchReport['environment'],
  browser: { userAgent: string; hardwareConcurrency?: number },
  timerResolution: number,
): [string, string][] {
  return [
    ['Browser (user agent)', browser.userAgent],
    ['Logical processors, as the browser reports them', browser.hardwareConcurrency ? String(browser.hardwareConcurrency) : 'not reported'],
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

/** The earlier step of the same run, if the preset has one: the base for the difference codecs. */
export function baseOf(manifest: Manifest, preset: Preset): Preset | null {
  const earlier = manifest.presets.filter((p) => p.step < preset.step)
  return earlier.length ? earlier.reduce((a, b) => (a.step > b.step ? a : b)) : null
}

export async function init(): Promise<void> {
  const here = new URL('./', location.href).href
  let manifest: Manifest
  try {
    const response = await fetch(new URL('presets/presets.json', here))
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    manifest = (await response.json()) as Manifest
  } catch (e) {
    $('file-error').textContent = `The presets could not be listed (${e instanceof Error ? e.message : String(e)}). Reload the page.`
    manifest = { run: { model: '', optimizer: '', data: '', seed: 0, script: '', torch: '' }, presets: [] }
  }

  let state: State = initial
  let selection: Selection = manifest.presets.length
    ? { kind: 'preset', preset: manifest.presets[manifest.presets.length - 1] }
    : { kind: 'file', picked: null, file: null }
  let label = ''

  const runtime = new Runtime({
    stage: (stage) => dispatch({ type: 'stage', stage }),
    ready: (seconds) => dispatch({ type: 'ready', seconds }),
    progress: (done, total, codec) => dispatch({ type: 'progress', done, total, codec }),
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
    state = reduce(state, event)
    render()
    moveFocus(before, state)
  }

  /** Put keyboard focus where the next step is when a load or a run ends, so that it never falls to the page body. */
  function moveFocus(before: State, after: State): void {
    if (after.kind === 'broken') $('problem-retry').focus()
    else if (before.kind === 'broken' && after.kind === 'loading') $('load').focus()
    else if (before.kind === 'loading' && after.kind === 'ready') document.querySelector<HTMLInputElement>('input[name=input]:checked')?.focus()
    else if (before.kind === 'running' && after.kind === 'ready' && after.outcome) $('h-results').focus()
  }

  const chosenCodecs = () => [...document.querySelectorAll<HTMLInputElement>('#candidates input:checked:not(:disabled)')].map((i) => i.value)
  const canRun = () =>
    state.kind === 'ready' && (selection.kind === 'preset' || selection.picked !== null) && chosenCodecs().length > 0

  function renderInputs(): void {
    const box = $('inputs')
    box.replaceChildren(box.querySelector('legend')!)
    const options: [string, string, string][] = [
      ...manifest.presets.map((p): [string, string, string] => [p.id, p.title, `${mib(p.bytes)} archive`]),
      ['file', 'Your own file', 'a .safetensors file'],
    ]
    for (const [id, title, note] of options) {
      const label = document.createElement('label')
      label.className = 'choice'
      const input = document.createElement('input')
      input.type = 'radio'
      input.name = 'input'
      input.value = id
      input.checked = id === 'file' ? selection.kind === 'file' : selection.kind === 'preset' && selection.preset.id === id
      input.onchange = () => {
        $('file-error').textContent = ''
        selection = id === 'file' ? { kind: 'file', picked: null, file: null } : { kind: 'preset', preset: manifest.presets.find((p) => p.id === id)! }
        render()
      }
      const text = document.createElement('span')
      text.append(title, ' ')
      const small = document.createElement('small')
      small.textContent = note
      text.append(small)
      label.append(input, text)
      box.append(label)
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
    $('drop').hidden = selection.kind !== 'file'
    $('file-hint').textContent =
      selection.kind === 'file' && selection.picked
        ? `${selection.picked.name}, ${mib(selection.picked.size)}, ${Object.keys(selection.picked.roles).length} tensors. Roles by name: a last name part of exp_avg, exp_avg_sq, max_exp_avg_sq, momentum_buffer, or step takes the role of the library's OptimizerSchema; every other tensor is a weight.`
        : ''
  }

  function renderCandidates(): void {
    const keep = new Set(chosenCodecs())
    const first = $('candidates').childElementCount === 0
    const base = selection.kind === 'preset' ? baseOf(manifest, selection.preset) : null
    const box = $('candidates')
    box.replaceChildren()
    for (const [group, title] of GROUPS) {
      const members = CANDIDATES.filter((c) => c.group === group)
      if (!members.length) continue
      const set = document.createElement('fieldset')
      set.className = 'choices'
      const legend = document.createElement('legend')
      legend.textContent = title
      set.append(legend)
      for (const c of members) {
        const label = document.createElement('label')
        label.className = 'choice'
        const input = document.createElement('input')
        input.type = 'checkbox'
        input.value = c.id
        const note =
          group === 'unavailable'
            ? UNAVAILABLE[c.id]
            : group === 'delta'
              ? base
                ? `against step ${base.step}`
                : 'needs an earlier checkpoint of the same run; only the later preset has one'
              : ''
        input.disabled = group === 'unavailable' || (group === 'delta' && base === null)
        input.checked = !input.disabled && (first ? group !== 'lossy' : keep.has(c.id))
        input.onchange = render
        const text = document.createElement('span')
        const code = document.createElement('code')
        code.textContent = c.id
        text.append(code)
        if (note) {
          const small = document.createElement('small')
          small.textContent = note
          text.append(' ', small)
        }
        label.append(input, text)
        set.append(label)
      }
      box.append(set)
    }
  }

  function problemOf(error: DemoError | null, retry: boolean): void {
    $('problem').hidden = error === null
    if (error === null) return
    const m = messageFor(error)
    $('problem-title').textContent = m.title
    $('problem-hint').textContent = m.hint
    $('problem-detail').textContent = error.detail
    $('problem-retry').hidden = !retry
  }

  function render(): void {
    const s = state
    renderNotes()
    const load = $<HTMLButtonElement>('load')
    load.hidden = s.kind === 'broken' // the message below carries its own Try again button
    // A pressed button stays focusable, marked aria-disabled, while its work runs, so that focus stays on it.
    load.disabled = s.kind !== 'idle' && s.kind !== 'loading'
    load.setAttribute('aria-disabled', String(s.kind === 'loading'))
    load.textContent = s.kind === 'idle' ? 'Load the library' : s.kind === 'loading' ? 'Loading…' : 'Library loaded'
    $('load-status').textContent =
      s.kind === 'loading'
        ? STAGE_TEXT[s.stage]
        : s.kind === 'ready' || s.kind === 'running'
          ? `Ready. Loading took ${s.loadSeconds.toFixed(1)} s on this device.`
          : ''
    $('run-status').textContent =
      s.kind === 'running'
        ? `Running ${s.codec || '…'} (${Math.min(s.done + 1, s.total)} of ${s.total})`
        : s.kind === 'ready' && s.outcome
          ? 'Done. The results are below.'
          : s.kind === 'ready' && s.error
            ? 'The comparison did not finish. The message is below.'
            : ''
    problemOf(s.kind === 'broken' ? s.error : s.kind === 'ready' ? s.error : null, s.kind === 'broken')
    const run = $<HTMLButtonElement>('run')
    run.disabled = s.kind !== 'running' && !canRun()
    run.setAttribute('aria-disabled', String(s.kind === 'running'))
    document.querySelectorAll<HTMLInputElement>('input[name=input], #file').forEach((i) => (i.disabled = s.kind === 'running'))
    const outcome = s.kind === 'ready' ? s.outcome : null
    $('outcome').hidden = outcome === null
    if (outcome) {
      const kb = outcome.stats
      $('outcome-summary').textContent =
        `${outcome.label}: ${mib(kb.rawBytes)} of tensors. ` +
        `The WebAssembly heap grew to ${mib(kb.heapBytes)}.`
      const tick = kb.timerResolution
      renderReport(outcome.report, {
        timing: { resolution: tick, shortest: TIMED_TICKS * tick },
        environment: environmentRows(outcome.report.environment, navigator, tick),
      })
      $('outcome').dataset.report = JSON.stringify(outcome.report.rows)
      const e = outcome.report.environment
      $('throughput-note').textContent =
        `Throughput is in MB/s of raw data, 1 MB being 10^6 bytes, the unit of the paper and of jabara bench; sizes are in KiB and MiB, powers of 1024 bytes. The best time is beside it. Each value is the best of ${e.repeats} repeat(s); the line under it runs from the slowest repeat to the best. Each chart is scaled to the codecs of its role. ` +
        `The clock of this browser ticks every ${fmtTick(tick)}, so a time read off it can be off by one tick. ` +
        `A cell whose best time is under ${TIMED_TICKS} ticks (${fmtSeconds(TIMED_TICKS * tick, tick)}) says "below timer resolution" instead of a time and a throughput. Sizes and the round-trip column do not depend on the clock.`
      $('env-note').textContent =
        `Each timing is the best of ${e.repeats} repeat(s) after ${e.warmup_passes} warm-up pass, on ${e.threads} thread, which was kept busy for ${fmtSpin(e.spin_seconds)}, untimed, before each timed pass. ` +
        'The browser reports no load average, no processor name, and no processor count that Python can see, so the table leaves them out. ' +
        'The processor count shown is the one the browser gives to pages, which can be lower than the device has.'
    }
  }

  async function pick(file: File): Promise<void> {
    $('file-error').textContent = ''
    const result = await inspect(file)
    if (isError(result)) {
      selection = { kind: 'file', picked: null, file: null }
      const m = messageFor(result)
      $('file-error').textContent = `${m.title} ${m.hint}${result.detail ? ` (${result.detail})` : ''}`
    } else {
      selection = { kind: 'file', picked: result, file }
    }
    renderInputs()
    render()
  }

  $('load').onclick = () => {
    if (state.kind !== 'idle' && state.kind !== 'broken') return
    dispatch({ type: 'load' })
    runtime.load(here)
  }
  $('problem-retry').onclick = $('load').onclick
  const fileInput = $<HTMLInputElement>('file')
  fileInput.onchange = () => {
    if (fileInput.files?.[0]) void pick(fileInput.files[0])
  }
  const drop = $('drop')
  drop.ondragover = (e) => {
    e.preventDefault()
    drop.classList.add('over')
  }
  drop.ondragleave = () => drop.classList.remove('over')
  drop.ondrop = (e) => {
    e.preventDefault()
    drop.classList.remove('over')
    if (e.dataTransfer?.files[0]) void pick(e.dataTransfer.files[0])
  }

  $('run').onclick = async () => {
    const codecs = chosenCodecs()
    if (!canRun()) return
    if (selection.kind === 'preset') {
      const base = baseOf(manifest, selection.preset)
      const usesBase = codecs.some((c) => CANDIDATES.find((x) => x.id === c)?.group === 'delta')
      label = selection.preset.title
      dispatch({ type: 'run', total: codecs.length })
      runtime.run({ kind: 'preset', url: new URL(`presets/${selection.preset.file}`, here).href }, usesBase && base ? new URL(`presets/${base.file}`, here).href : null, codecs)
      return
    }
    const { picked, file } = selection
    if (!picked || !file) return
    label = picked.name
    dispatch({ type: 'run', total: codecs.length })
    let buffer: ArrayBuffer
    try {
      buffer = await file.arrayBuffer()
    } catch (e) {
      // The read failed in this page before anything reached the worker, so the runtime stays loaded and ready.
      dispatch({ type: 'error', error: { code: 'unreadable-file', detail: e instanceof Error ? `${e.name}: ${e.message}` : String(e) } })
      return
    }
    runtime.run({ kind: 'file', buffer, roles: picked.roles }, null, codecs)
  }

  $('load-text').textContent =
    `Nothing is downloaded until you press the button. The load fetches about ${DOWNLOAD_MB} MB: the Python runtime and its packages from ${PYODIDE_HOST}, then the Jabara wheel from this site.`
  const cap = MAX_TENSOR_VALUES.toLocaleString('en')
  $('drop-note').textContent =
    `Up to ${MAX_FILE_BYTES / MIB} MiB, with at most ${cap} values in any one tensor (${(MAX_TENSOR_VALUES * 4) / MIB} MiB of float32). ` +
    'The size is checked before the file is read, and the tensors from its header alone. The file stays in this browser and is not uploaded.'
  $('about').textContent =
    `The page calls jabara.bench.compare on the tensors you choose, one codec at a time, inside a Web Worker, with Pyodide ${PYODIDE_VERSION}. The sizes and the bit-exact flag are the library's own and do not depend on the device.`
  const limits = [
    `A dropped file may be at most ${MAX_FILE_BYTES / MIB} MiB, with at most ${cap} values in any one tensor. The memory a run takes grows with the largest tensor. ` +
      'Within these limits, the largest WebAssembly heap measured was 574 MiB, for a 64 MiB file of two float64 tensors at the cap, in Chromium, Firefox, and WebKit on a desktop computer. Phones were not measured.',
    `${Object.keys(UNAVAILABLE).join(', ')} is not available: its package has no WebAssembly build, so the library skips it here.`,
    'One thread. The WebAssembly build cannot start a second one, so every run uses a single thread.',
    'Times come from this browser and device and are slower than native code, so compare them only with times from the same browser and device. ' +
      "The codecs of one run take turns on one thread in one process and can change each other's times, so the rows of a run are not independent measurements.",
    'The difference codecs run only on the presets, against the earlier step of the same run.',
  ]
  $('limits').replaceChildren(...limits.map((t) => Object.assign(document.createElement('li'), { textContent: t })))

  renderInputs()
  renderCandidates()
  render()
  // Choosing another input changes which codecs apply.
  document.addEventListener('change', (e) => {
    if ((e.target as HTMLInputElement).name === 'input') {
      renderCandidates()
      render()
    }
  })
}

