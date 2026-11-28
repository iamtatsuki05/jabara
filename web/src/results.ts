import {
  codecSummary,
  decodeSpeed,
  encodeSpeed,
  groupByRole,
  parseBench,
  parseManifest,
  ratio,
  type BenchReport,
  type BenchRow,
  type ManifestEntry,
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

function fmtRate(v: number): string {
  return v >= 100 ? v.toFixed(0) : v.toFixed(1)
}

function percent(row: BenchRow): number | null {
  const q = ratio(row)
  return q === null ? null : q * 100
}

function fmtMiB(bytes: number): string {
  return bytes >= 1024 * 1024 ? `${(bytes / 2 ** 20).toFixed(1)} MiB` : `${bytes} B`
}

function nameCell(row: BenchRow): HTMLElement {
  const th = el('th', 'cand', row.candidate)
  th.scope = 'row'
  th.append(el('span', 'codecs', codecSummary(row)))
  const tags = el('span', 'tags')
  if (row.needs_base) tags.append(el('span', 'tag', 'needs base'))
  if (row.check_decode) tags.append(el('span', 'tag', 'check decode'))
  if (row.fallback_tensors > 0) tags.append(el('span', 'tag', `fallback × ${row.fallback_tensors}`))
  if (tags.childElementCount) th.append(tags)
  return th
}

function sizeCell(row: BenchRow, kind: Kind, max: number): HTMLElement {
  const td = el('td')
  td.dataset.label = 'Stored / raw'
  const p = percent(row)
  if (p === null) {
    td.append(el('span', 'val', 'n/a'))
    return td
  }
  const text = `${p.toFixed(1)}%`
  td.append(el('span', 'val', text), bar(p / 100, max, kind, `Stored is ${text} of ${fmtMiB(row.raw_bytes)}`))
  td.firstElementChild!.append(el('small', '', `${fmtMiB(row.stored_bytes)} of ${fmtMiB(row.raw_bytes)}`))
  return td
}

function speedCell(label: string, speed: Speed, kind: Kind, max: number): HTMLElement {
  const td = el('td')
  td.dataset.label = label
  if (speed.kind === 'failed') {
    const box = el('span', 'fail', 'failed')
    box.append(el('small', '', speed.error))
    td.append(box)
  } else if (speed.kind === 'untimed') {
    td.append(el('span', 'val', 'not timed'))
  } else {
    const { best, slowest, runs } = speed.spread
    const small = el('small', '', runs > 1 ? `${fmtRate(slowest)} to ${fmtRate(best)}, ${runs} runs` : '1 run')
    const val = el('span', 'val', `${fmtRate(best)} MiB/s`)
    val.append(small)
    td.append(val, range(slowest, best, max, kind, `${label} ${fmtRate(slowest)} to ${fmtRate(best)} MiB/s over ${runs} runs`))
  }
  return td
}

function roundTripCell(row: BenchRow): HTMLElement {
  const td = el('td')
  td.dataset.label = 'Round trip'
  if (row.decode_error !== null) {
    td.append(el('span', 'fail', 'decode failed, not bit-exact'))
  } else if (row.lossless) {
    td.append(row.bit_exact ? el('span', '', 'bit-exact') : el('span', 'fail', 'not bit-exact, though the codec claims lossless'))
  } else {
    const err = row.max_abs_err === null ? 'unknown' : row.max_abs_err.toExponential(2)
    td.append(el('span', '', `${row.bit_exact ? 'bit-exact' : 'not bit-exact'}, max abs error ${err}`))
  }
  return td
}

interface Scales {
  size: number
  encode: number
  decode: number
}

function speedMax(rows: BenchRow[], pick: (r: BenchRow) => Speed): number {
  return Math.max(1, ...rows.map((r) => {
    const s = pick(r)
    return s.kind === 'rate' ? s.spread.best : 0
  }))
}

function table(rows: BenchRow[], kind: Kind, scales: Scales): HTMLElement {
  const wrap = el('div', 'table-wrap')
  const t = el('table', 'results')
  t.createCaption().className = 'sr-only'
  t.caption!.textContent = `${kind} candidates`
  const head = t.createTHead().insertRow()
  for (const h of ['Candidate', 'Stored / raw', 'Encode throughput', 'Decode throughput', 'Round trip']) {
    const th = el('th', '', h)
    th.scope = 'col'
    head.append(th)
  }
  const body = t.createTBody()
  for (const row of rows) {
    const tr = body.insertRow()
    tr.append(
      nameCell(row),
      sizeCell(row, kind, scales.size),
      speedCell('Encode', encodeSpeed(row), kind, scales.encode),
      speedCell('Decode', decodeSpeed(row), kind, scales.decode),
      roundTripCell(row),
    )
  }
  wrap.append(t)
  return wrap
}

function group(kind: Kind, rows: BenchRow[], scales: Scales): HTMLElement {
  const box = el('div')
  const h = el('h3', 'group-title')
  const swatch = el('span', 'swatch')
  swatch.style.background = `var(--${kind})`
  swatch.setAttribute('aria-hidden', 'true')
  const [title, note] =
    kind === 'lossless'
      ? ['Lossless', 'the decoded bytes should equal the input']
      : ['Lossy', 'the decoded bytes differ by the recorded error']
  h.append(swatch, title, el('small', '', note))
  box.append(h, rows.length ? table(rows, kind, scales) : el('p', 'empty', 'No candidate in this group for this role.'))
  return box
}

export function renderReport(report: BenchReport): void {
  const roles = $('roles')
  roles.replaceChildren()
  for (const g of groupByRole(report)) {
    const rows = [...g.lossless, ...g.lossy]
    const scales: Scales = {
      size: Math.max(1, ...rows.map((r) => ratio(r) ?? 0)),
      encode: speedMax(rows, encodeSpeed),
      decode: speedMax(rows, decodeSpeed),
    }
    const section = el('section')
    section.append(el('h2', '', `Role: ${g.role}`), group('lossless', g.lossless, scales), group('lossy', g.lossy, scales))
    roles.append(section)
  }
  const e = report.environment
  const fields: [string, string][] = [
    ['jabara', e.jabara],
    ['Python', e.python],
    ['Platform', e.platform],
    ['Machine', e.machine],
    ['CPU', e.cpu_model ?? 'not reported'],
    ['CPU count', e.cpu_count === null ? 'not reported' : String(e.cpu_count)],
    ['Load average, 1 min, before the run', e.load_average_1m === null ? 'not reported' : e.load_average_1m.toFixed(2)],
    ['Threads', String(e.threads)],
    ['Repeats', String(e.repeats)],
    ['Warm-up passes', String(e.warmup_passes)],
    ['Chunk size', fmtMiB(e.chunk_size)],
    ['numpy', e.numpy],
    ['zstandard', e.zstandard],
    ['Optional packages', Object.entries(e.optional_packages).map(([k, v]) => `${k} ${v}`).join(', ') || 'none loaded'],
  ]
  $('env').replaceChildren(...fields.flatMap(([k, v]) => [el('dt', '', k), el('dd', '', v)]))
}

async function fetchJson(file: string): Promise<unknown> {
  const response = await fetch(DATA_DIR + file)
  if (!response.ok) throw new Error(`${file}: HTTP ${response.status}`)
  return response.json()
}

async function show(entry: ManifestEntry): Promise<void> {
  const err = $('error')
  err.textContent = ''
  try {
    renderReport(parseBench(await fetchJson(entry.file)))
    $('banner').hidden = !entry.synthetic
    $('banner-text').textContent = entry.synthetic ? `Synthetic data. ${entry.note}` : ''
  } catch (e) {
    err.textContent = e instanceof Error ? e.message : String(e)
  }
}

async function init(): Promise<void> {
  try {
    const entries = parseManifest(await fetchJson('manifest.json'))
    const select = $<HTMLSelectElement>('report')
    entries.forEach((entry, i) => select.add(new Option(entry.title, String(i))))
    select.onchange = () => void show(entries[Number(select.value)])
    $('picker').hidden = entries.length < 2
    await show(entries[0])
  } catch (e) {
    $('error').textContent = e instanceof Error ? e.message : String(e)
  }
}

void init()

