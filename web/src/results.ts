import {
  chartScale,
  coarsen,
  decodeSpeed,
  encodeSpeed,
  fmtRate,
  groupByRole,
  isIdentity,
  isLosslessFallback,
  lossyCandidates,
  MIN_CHARTED_BYTES,
  overloaded,
  parseBench,
  parseManifest,
  problems,
  ratio,
  splitTiny,
  type BenchReport,
  type BenchRow,
  type ManifestEntry,
  type RoleGroups,
  type Speed,
} from './bench'
import { bar, range } from './charts'

const DATA_DIR = '../data/'

type Kind = 'lossless' | 'lossy'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string) {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (text !== undefined) node.textContent = text
  return node
}

function percent(row: BenchRow): number | null {
  const q = ratio(row)
  return q === null ? null : q * 100
}

const UNITS: [string, number][] = [['MiB', 2 ** 20], ['KiB', 2 ** 10]]

/** Bytes in the unit that suits `reference`, so that two numbers in one cell share a unit. */
export function fmtBytes(bytes: number, reference = bytes): string {
  const unit = UNITS.find(([, size]) => reference >= size)
  if (!unit) return `${bytes} B`
  const digits = bytes / unit[1] >= 10 ? 1 : 2
  return `${(bytes / unit[1]).toFixed(digits)} ${unit[0]}`
}

/** `codecSummary` as nodes: each id is a unit a line may not split, and so is "× count". */
function codecsLine(row: BenchRow): HTMLElement {
  const line = el('span', 'codecs')
  row.codecs.forEach((c, i) => line.append(i ? ', ' : '', el('span', 'id', c.codec_id), ' ', el('span', 'count', `× ${c.tensors}`)))
  return line
}

function nameCell(row: BenchRow, lossy: Set<string>): HTMLElement {
  const th = el('th', 'cand')
  th.scope = 'row'
  th.append(el('span', 'id', row.candidate), codecsLine(row))
  const tags = el('span', 'tags')
  if (isLosslessFallback(row, lossy)) tags.append(el('span', 'tag', 'coded losslessly'))
  if (row.needs_base) tags.append(el('span', 'tag', 'needs base'))
  if (row.check_decode) tags.append(el('span', 'tag', 'check decode'))
  if (row.fallback_tensors > 0) tags.append(el('span', 'tag', `fallback × ${row.fallback_tensors}`))
  if (tags.childElementCount) th.append(tags)
  return th
}

/**
 * A cell that names its column inside itself as well, as text a phone shows when it stacks the row, so the label is
 * translated with the page and read by a screen reader that no longer sees the table.
 */
function labelledCell(label: string): HTMLTableCellElement {
  const td = el('td')
  td.dataset.label = label
  td.append(el('span', 'cell-label', label))
  return td
}

function sizeCell(row: BenchRow, kind: Kind, max: number): HTMLElement {
  const td = labelledCell('Stored / raw')
  const p = percent(row)
  if (p === null) {
    td.append(el('span', 'val', 'n/a'))
    return td
  }
  const text = `${p.toFixed(1)}%`
  const val = el('span', 'val', text)
  val.append(el('small', '', `${fmtBytes(row.stored_bytes, row.raw_bytes)} of ${fmtBytes(row.raw_bytes)}`))
  td.append(val, bar(p / 100, max, kind, `Stored is ${text} of ${fmtBytes(row.raw_bytes)}`))
  return td
}

/** The clock the timings were taken with, in seconds: its tick, and the shortest best time worth showing. */
export interface Timing {
  resolution: number
  shortest: number
}

/**
 * Options of `renderReport`. `timing` adds the best time next to each throughput, and replaces both with "below
 * timer resolution" when the best time is under `timing.shortest`. `environment` replaces the rows of the
 * environment table.
 */
export interface RenderOptions {
  timing?: Timing
  environment?: [string, string][]
}

/** A time to the precision the clock has: tenths of a millisecond only when it ticks faster than a millisecond. */
export function fmtSeconds(s: number, resolution: number): string {
  return s >= 1 ? `${s.toFixed(2)} s` : `${(s * 1000).toFixed(resolution < 1e-3 ? 1 : 0)} ms`
}

/** The busy spin before each timed pass, `BenchEnvironment.spin_seconds`, in whole milliseconds. */
export function fmtSpin(s: number): string {
  return `${Math.round(s * 1000)} ms`
}

function speedCell(label: string, speed: Speed, kind: Kind, max: number, identity: boolean, seconds: number | null, timing?: Timing): HTMLElement {
  const td = labelledCell(label)
  if (speed.kind === 'failed') {
    const box = el('span', 'fail', 'failed')
    box.append(el('small', '', speed.error))
    td.append(box)
  } else if (speed.kind === 'untimed') {
    td.append(el('span', 'val', 'not timed'))
  } else if (speed.kind === 'coarse') {
    td.append(el('span', 'val', 'below timer resolution'))
  } else {
    const { best, slowest, runs } = speed.spread
    const range_ = runs > 1 ? `${fmtRate(slowest)} to ${fmtRate(best)}, ${runs} runs` : '1 run'
    const val = el('span', 'val', `${fmtRate(best)} MB/s`)
    // The identity baseline is a memory copy: its number is a reference, and drawing it would set the scale.
    const timed = timing && seconds !== null ? `best ${fmtSeconds(seconds, timing.resolution)}; ${range_}` : range_
    val.append(el('small', '', identity ? `baseline, not charted; ${timed}` : timed))
    td.append(val)
    if (!identity) {
      td.append(range(slowest, best, max, kind, `${label} ${fmtRate(slowest)} to ${fmtRate(best)} MB/s over ${runs} runs`))
    }
  }
  return td
}

function roundTripCell(row: BenchRow): HTMLElement {
  const td = labelledCell('Round trip')
  if (row.decode_error !== null) {
    td.append(el('span', 'fail', 'decode failed, not bit-exact'))
  } else if (row.lossless) {
    td.append(row.bit_exact ? el('span', '', 'bit-exact') : el('span', 'fail', 'not bit-exact, though the codec claims to be lossless'))
  } else {
    const err = row.max_abs_err === null ? 'unknown' : row.max_abs_err.toExponential(2)
    td.append(el('span', '', `${row.bit_exact ? 'bit-exact' : 'not bit-exact'}, largest error ${err}`))
  }
  return td
}

interface Scales {
  size: number
  encode: number
  decode: number
}

/** The speeds a table shows: with `timing`, a best time too short for the clock becomes `coarse`. */
function speeds(opts: RenderOptions): { encode: (r: BenchRow) => Speed; decode: (r: BenchRow) => Speed } {
  const t = opts.timing
  if (!t) return { encode: encodeSpeed, decode: decodeSpeed }
  return {
    encode: (r) => coarsen(encodeSpeed(r), r.encode_seconds, t.shortest),
    decode: (r) => coarsen(decodeSpeed(r), r.decode_seconds, t.shortest),
  }
}

function table(rows: BenchRow[], kind: Kind, scales: Scales, lossy: Set<string>, opts: RenderOptions): HTMLElement {
  const wrap = el('div', 'table-wrap')
  const t = el('table', 'results')
  t.createCaption().className = 'sr-only'
  t.caption!.textContent = `${kind} candidates`
  const head = t.createTHead().insertRow()
  for (const h of ['Candidate', 'Stored / raw', 'Encode, MB/s', 'Decode, MB/s', 'Round trip']) {
    const th = el('th', '', h)
    th.scope = 'col'
    head.append(th)
  }
  const body = t.createTBody()
  const speed = speeds(opts)
  for (const row of rows) {
    const tr = body.insertRow()
    const identity = isIdentity(row)
    tr.append(
      nameCell(row, lossy),
      sizeCell(row, kind, scales.size),
      speedCell('Encode', speed.encode(row), kind, scales.encode, identity, row.encode_seconds, opts.timing),
      speedCell('Decode', speed.decode(row), kind, scales.decode, identity, row.decode_seconds, opts.timing),
      roundTripCell(row),
    )
  }
  wrap.append(t)
  return wrap
}

function group(kind: Kind, rows: BenchRow[], scales: Scales, lossy: Set<string>, opts: RenderOptions): HTMLElement {
  const box = el('div')
  const h = el('h3', 'group-title')
  const swatch = el('span', 'swatch')
  swatch.style.background = `var(--${kind})`
  swatch.setAttribute('aria-hidden', 'true')
  const [title, note] =
    kind === 'lossless'
      ? ['Lossless', 'the decoded bytes should equal the input']
      : ['Lossy', 'the decoded bytes may differ by the recorded error']
  h.append(swatch, `${title} `, el('small', '', note))
  box.append(h, rows.length ? table(rows, kind, scales, lossy, opts) : el('p', 'empty', 'No candidate in this group for this role.'))
  return box
}

function roleSection(g: RoleGroups, lossy: Set<string>, opts: RenderOptions): HTMLElement {
  const rows = [...g.lossless, ...g.lossy]
  const scales: Scales = {
    size: Math.max(1, ...rows.map((r) => ratio(r) ?? 0)),
    encode: chartScale(rows, speeds(opts).encode),
    decode: chartScale(rows, speeds(opts).decode),
  }
  const section = el('section')
  section.append(el('h2', '', `Role: ${g.role}`), group('lossless', g.lossless, scales, lossy, opts), group('lossy', g.lossy, scales, lossy, opts))
  return section
}

function tinyNote(tiny: RoleGroups[]): HTMLElement[] {
  if (tiny.length === 0) return []
  const list = tiny.map((g) => `${g.role} (${g.rawBytes} B)`).join(', ')
  const note = el('p', 'notes-line', `Not charted, under ${MIN_CHARTED_BYTES / 1024} KiB raw, too small for a meaningful percentage: ${list}.`)
  const bad = tiny.flatMap(problems)
  return bad.length ? [note, el('p', 'error', `Problems in those roles: ${bad.join('; ')}.`)] : [note]
}

function environmentNote(e: BenchReport['environment']): string {
  const load =
    e.load_average_1m === null || e.cpu_count === null
      ? 'The load average or the CPU count was not reported, so the load of the machine is unknown.'
      : `The 1-minute load average before the run was ${e.load_average_1m.toFixed(2)} on ${e.cpu_count} CPUs. ` +
        'The load average is the number of processes that were running or waiting to run, averaged over the last ' +
        'minute. Below the CPU count, every process had a core. Above it, some waited, so timings come out slower ' +
        'and less steady than on an idle machine.'
  return (
    `${load} Each timing is the best of ${e.repeats} repeat${e.repeats === 1 ? '' : 's'} after ${e.warmup_passes} warm-up pass${e.warmup_passes === 1 ? '' : 'es'}, on ${e.threads} thread${e.threads === 1 ? '' : 's'}. ` +
    `Before each timed pass, the threads of the run were kept busy for ${fmtSpin(e.spin_seconds)}, untimed. A timing is the codec's share of a save or load, not a prediction of how long one takes.`
  )
}

function cautionText(e: BenchReport['environment']): string {
  return (
    `Caution: the load average before this run, ${e.load_average_1m!.toFixed(2)}, was above the CPU count, ${e.cpu_count}. ` +
    'The machine was busy, so the throughput numbers are lower and less steady than an idle machine would give. ' +
    'Sizes and round-trip results do not depend on load.'
  )
}

/**
 * The machine and the software that measured a report, from its environment, and the commit of the code when the
 * manifest records one. `jabara bench` codes on the CPU, so no GPU took part in any timing.
 */
export function machineRows(e: BenchReport['environment'], commit?: string): [string, string][] {
  const { torch, zipnn, ...others } = e.optional_packages
  return [
    ['CPU', `${e.cpu_model ?? 'model not reported'}, ${e.cpu_count === null ? 'count not reported' : `${e.cpu_count} logical CPUs`}`],
    ['GPU', 'none: jabara bench codes on the CPU'],
    ['Threads', String(e.threads)],
    ['Repeats', String(e.repeats)],
    ['Warm-up passes', String(e.warmup_passes)],
    ['Busy spin before each timed pass', fmtSpin(e.spin_seconds)],
    ['Chunk size', fmtBytes(e.chunk_size)],
    ['Operating system', e.platform],
    ['Machine', e.machine],
    ['Python', e.python],
    ['jabara', e.jabara],
    ['numpy', e.numpy],
    ['zstandard', e.zstandard],
    ['zipnn', zipnn ?? 'not loaded'],
    ['torch', torch ?? 'not loaded'],
    ...Object.entries(others).map(([k, v]): [string, string] => [k, v]),
    ...(commit === undefined ? [] : [['Commit', commit] as [string, string]]),
    ['Load average, 1 min, before the run', e.load_average_1m === null ? 'not reported' : e.load_average_1m.toFixed(2)],
  ]
}

export function renderReport(report: BenchReport, opts: RenderOptions = {}): void {
  const lossy = lossyCandidates(report)
  const { charted, tiny } = splitTiny(groupByRole(report))
  $('roles').replaceChildren(...charted.map((g) => roleSection(g, lossy, opts)), ...tinyNote(tiny))
  const e = report.environment
  const fields = opts.environment ?? machineRows(e)
  $('env').replaceChildren(...fields.flatMap(([k, v]) => [el('dt', '', k), el('dd', '', v)]))
  $('env-note').textContent = environmentNote(e)
  $('throughput-note').textContent =
    `Throughput is in MB/s of raw data, where 1 MB is 10^6 bytes, as jabara bench reports it. Sizes are in KiB and MiB, powers of 1024 bytes. Each value is the best of ${e.repeats} repeat${e.repeats === 1 ? '' : 's'}; the line under it runs from the slowest repeat to the best, and the dot marks the best. Each chart is scaled to the codecs of its role, not to raw/1.`
  $('caution').hidden = !overloaded(e)
  $('caution-text').textContent = overloaded(e) ? cautionText(e) : ''
  $('environment').hidden = false
}

/** Remove everything a report put on the page, so that an error is never shown beside the previous report. */
function clear(): void {
  $('roles').replaceChildren()
  $('env').replaceChildren()
  $('env-note').textContent = ''
  $('throughput-note').textContent = ''
  $('environment').hidden = true
  $('banner').hidden = true
  $('banner-text').textContent = ''
  $('provenance').hidden = true
  $('provenance-text').textContent = ''
  $('caution').hidden = true
  $('caution-text').textContent = ''
}

async function fetchJson(file: string): Promise<unknown> {
  const response = await fetch(DATA_DIR + file)
  if (!response.ok) throw new Error(`${file}: HTTP ${response.status}`)
  try {
    return await response.json()
  } catch (e) {
    throw new Error(`${file}: ${e instanceof Error ? e.message : String(e)}`)
  }
}

let latest = 0

/** Load and show one report. A later call supersedes an earlier one that is still loading. */
export async function show(entry: ManifestEntry): Promise<void> {
  const mine = ++latest
  $('error').textContent = ''
  try {
    const report = parseBench(await fetchJson(entry.file))
    if (mine !== latest) return
    renderReport(report, { environment: machineRows(report.environment, entry.commit) })
    $('banner').hidden = !entry.synthetic
    $('banner-text').textContent = entry.synthetic ? `Synthetic data. ${entry.note}` : ''
    $('provenance').hidden = entry.synthetic
    $('provenance-text').textContent = entry.synthetic ? '' : entry.note
  } catch (e) {
    if (mine !== latest) return
    clear()
    $('error').textContent = e instanceof Error ? e.message : String(e)
  }
}

export async function init(): Promise<void> {
  try {
    const entries = parseManifest(await fetchJson('manifest.json'))
    const select = $<HTMLSelectElement>('report')
    // One group per run of measured or synthetic entries, so the options keep the manifest's order.
    let group: HTMLOptGroupElement | undefined
    entries.forEach((entry, i) => {
      if (!group || (group.label === 'Synthetic data') !== entry.synthetic) {
        group = document.createElement('optgroup')
        group.label = entry.synthetic ? 'Synthetic data' : 'Measured results'
        select.append(group)
      }
      group.append(new Option(entry.title, String(i)))
    })
    select.onchange = () => void show(entries[Number(select.value)])
    $('picker').hidden = entries.length < 2
    await show(entries[0])
  } catch (e) {
    clear()
    $('error').textContent = e instanceof Error ? e.message : String(e)
  }
}
