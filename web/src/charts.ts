const NS = 'http://www.w3.org/2000/svg'

function svg(width: number, height: number, label: string): SVGSVGElement {
  const node = document.createElementNS(NS, 'svg')
  node.setAttribute('viewBox', `0 0 ${width} ${height}`)
  node.setAttribute('role', 'img')
  node.setAttribute('aria-label', label)
  node.setAttribute('class', 'cell-chart')
  return node
}

function shape<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>) {
  const node = document.createElementNS(NS, tag)
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v))
  return node
}

const W = 160
const COLOR = (kind: 'lossless' | 'lossy') => `var(--${kind})`

/** A thin bar from 0 to `fraction` of `max`. A tick marks 1 (100%) when the scale reaches past it. */
export function bar(fraction: number, max: number, kind: 'lossless' | 'lossy', label: string): SVGSVGElement {
  const node = svg(W, 12, label)
  const width = Math.max(2, Math.min(fraction / max, 1) * W)
  node.append(shape('line', { class: 'track', x1: 0, x2: W, y1: 11, y2: 11, 'stroke-width': 1 }))
  // Square at the baseline (x = 0), rounded 4px at the data end.
  const r = Math.min(4, width / 2)
  node.append(
    shape('path', {
      d: `M0 1 H${width - r} a${r} ${r} 0 0 1 ${r} ${r} v${10 - 2 * r} a${r} ${r} 0 0 1 ${-r} ${r} H0 Z`,
      fill: COLOR(kind),
    }),
  )
  if (max > 1) {
    const x = W / max
    node.append(shape('line', { class: 'ref', x1: x, x2: x, y1: 0, y2: 12, 'stroke-width': 1 }))
  }
  return node
}

/** A line from the slowest to the fastest run with a dot at the fastest, on a scale from 0 to `max`. */
export function range(slowest: number, best: number, max: number, kind: 'lossless' | 'lossy', label: string) {
  const node = svg(W, 12, label)
  const x = (v: number) => 5 + Math.min(v / max, 1) * (W - 10)
  node.append(shape('line', { class: 'track', x1: 0, x2: W, y1: 6, y2: 6, 'stroke-width': 1 }))
  node.append(shape('line', { x1: x(slowest), x2: x(best), y1: 6, y2: 6, stroke: COLOR(kind), 'stroke-width': 2 }))
  node.append(shape('circle', { cx: x(best), cy: 6, r: 4, fill: COLOR(kind) }))
  return node
}
