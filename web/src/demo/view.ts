import { fmtBytes } from '../results'
import { codecInfo, groupTitle, roleInfo } from './codecs'
import type { Group } from './config'
import { bars, type Bar, type CodecResult, type Summary, type Verdict } from './summary'

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (text !== undefined) node.textContent = text
  return node
}

/** A codec id or other code name: never translated by the browser, never split at its hyphens. */
export function code(text: string): HTMLElement {
  const node = el('code', 'id', text)
  node.translate = false
  return node
}

export const percent = (stored: number, raw: number): string => (raw > 0 ? `${((100 * stored) / raw).toFixed(1)}%` : 'n/a')
export const fmtError = (e: number | null): string => (e === null ? 'unknown' : e.toExponential(2))

export const CHECK = 'M4 12.5l5 5L20 6.5'
export const CROSS = 'M6 6l12 12M18 6L6 18'
const WAVE = 'M3 12c3-6 6-6 9 0s6 6 9 0'

export function icon(path: string): SVGSVGElement {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  svg.setAttribute('viewBox', '0 0 24 24')
  svg.setAttribute('aria-hidden', 'true')
  svg.setAttribute('class', 'icon')
  const p = document.createElementNS('http://www.w3.org/2000/svg', 'path')
  p.setAttribute('d', path)
  svg.append(p)
  return svg
}

/** The badge beside a bar: the round trip as the proof it is, or the change a lossy codec made. */
export function chip(v: Verdict | null): HTMLElement {
  if (v === null) return el('span', 'chip pending', 'Not run yet')
  const box = el('span', `chip ${v.kind}`)
  switch (v.kind) {
    case 'exact':
      box.append(icon(CHECK), 'Bit-exact')
      break
    case 'unchanged':
      box.append(icon(CHECK), 'Lossy, but bit-exact here')
      break
    case 'changed':
      box.append(icon(WAVE), 'Values changed', el('small', '', `max error ${fmtError(v.maxAbsErr)} (${roleInfo(v.role).label.toLowerCase()})`))
      break
    case 'mismatch':
      box.append(icon(CROSS), 'Not bit-exact', el('small', '', `in ${v.roles.map((r) => roleInfo(r).label.toLowerCase()).join(', ')}`))
      break
    case 'failed':
      box.append(icon(CROSS), 'Decode failed', el('small', '', v.error))
      break
  }
  return box
}

/**
 * The checkpoint drawn as what it is: one block per role, as wide as its raw bytes, and a legend with the sizes.
 * Without a summary it is the empty frame of the same height, so that the result does not move the page.
 */
export function partsFigure(s: Summary | null): HTMLElement {
  const box = el('div', 'parts-figure')
  const bar = el('div', 'parts-bar')
  if (s === null) {
    bar.append(el('span', 'block placeholder'))
    const legend = el('ul', 'parts-legend')
    legend.append(el('li', 'placeholder-text', 'The parts of the checkpoint, with their sizes, appear here after the run.'))
    box.append(bar, legend)
    return box
  }
  bar.setAttribute('role', 'img')
  bar.setAttribute('aria-label', `The checkpoint by part: ${s.roles.map((r) => `${roleInfo(r.role).label} ${fmtBytes(r.raw)}`).join(', ')}`)
  const legend = el('ul', 'parts-legend')
  for (const r of s.roles) {
    const info = roleInfo(r.role)
    const share = s.raw > 0 ? r.raw / s.raw : 0
    const block = el('span', `block role-${info.slot}`)
    // A zero basis makes the width follow the share alone, whatever the label inside.
    block.style.flex = `${share} 1 0`
    if (share >= 0.12) block.textContent = `${Math.round(share * 100)}%`
    if (share === 0) block.hidden = true
    bar.append(block)
    const item = el('li')
    const name = el('span', 'name')
    name.append(el('span', `swatch role-${info.slot}`), info.label)
    item.append(name, el('span', 'size', fmtBytes(r.raw)))
    legend.append(item)
  }
  box.append(bar, legend)
  return box
}

/** The group a row belongs to, and its heading. */
function groupBlock(group: Group, base: number | null): { box: HTMLElement; list: HTMLElement } {
  const box = el('div', `group group-${group}`)
  const h = el('h3', 'group-title')
  const { title, note } = groupTitle(group, base)
  h.append(title, ' ', el('small', '', note))
  const list = el('ul', 'bars')
  box.append(h, list)
  return { box, list }
}

export interface RowSpec {
  candidate: string
  group: Group
  result: CodecResult | null
}

/** One row: the codec's name, a track that holds one segment per role, the value, and the badge. */
function row(spec: RowSpec, roles: string[], i: number): HTMLElement {
  const li = el('li', `bar-row${spec.group === 'lossy' ? ' lossy' : ''}`)
  li.dataset.candidate = spec.candidate
  li.style.setProperty('--i', String(i))
  const name = el('span', 'bar-name')
  const info = codecInfo(spec.candidate)
  name.append(el('span', 'label', info.label))
  name.title = spec.candidate
  const track = el('span', 'bar-track')
  track.tabIndex = spec.result ? 0 : -1
  if (spec.result) track.setAttribute('role', 'img')
  const fill = el('span', 'bar-fill')
  for (const role of roles) {
    const seg = el('span', `seg role-${roleInfo(role).slot}`)
    seg.dataset.role = role
    fill.append(seg)
  }
  const mark = el('span', 'raw-mark')
  mark.hidden = true
  track.append(fill, mark)
  const value = el('span', 'bar-value')
  value.append(el('strong', '', spec.result ? '' : '–'), el('small', ''))
  li.append(name, track, value, chip(spec.result?.verdict ?? null))
  return li
}

/**
 * The chart: one row per codec in the groups the page lists. With results, `apply` then sizes the segments; the rows
 * are built once so that switching the view moves the bars instead of redrawing them.
 */
export function chart(specs: RowSpec[], roles: string[], base: number | null): HTMLElement {
  const root = el('div', 'chart-groups')
  const blocks = new Map<Group, HTMLElement>()
  specs.forEach((spec, i) => {
    let list = blocks.get(spec.group)
    if (!list) {
      const g = groupBlock(spec.group, base)
      root.append(g.box)
      blocks.set(spec.group, g.list)
      list = g.list
    }
    list.append(row(spec, roles, i))
  })
  return root
}

/** The parts of one bar as words, for the track's accessible name and the tooltip. */
export function describe(bar: Bar): string {
  const info = codecInfo(bar.result.candidate)
  const parts = bar.parts.map((p) => `${roleInfo(p.role).label} ${fmtBytes(p.stored, p.raw)} of ${fmtBytes(p.raw)}`)
  return `${info.label}: ${fmtBytes(bar.stored, bar.raw)}, ${percent(bar.stored, bar.raw)} of ${fmtBytes(bar.raw)}. ${parts.join('; ')}.`
}

/** Size every row for the whole checkpoint (`role` null) or for one role. */
export function apply(root: HTMLElement, s: Summary, role: string | null): void {
  const view = bars(s, role)
  const rows = new Map([...root.querySelectorAll<HTMLElement>('li[data-candidate]')].map((li) => [li.dataset.candidate, li]))
  for (const bar of view.bars) {
    const li = rows.get(bar.result.candidate)
    if (!li) continue
    for (const seg of li.querySelectorAll<HTMLElement>('.seg')) {
      const part = bar.parts.find((p) => p.role === seg.dataset.role)
      const share = part && view.scale > 0 ? part.stored / view.scale : 0
      seg.style.width = `${share * 100}%`
      seg.classList.toggle('zero', share < 0.004)
    }
    const mark = li.querySelector<HTMLElement>('.raw-mark')!
    mark.hidden = view.scale <= view.raw
    mark.style.left = `${(view.raw / view.scale) * 100}%`
    li.querySelector('.bar-track')!.setAttribute('aria-label', describe(bar))
    li.querySelector('.bar-value strong')!.textContent = percent(bar.stored, bar.raw)
    li.querySelector('.bar-value small')!.textContent = fmtBytes(bar.stored, bar.raw)
  }
}
