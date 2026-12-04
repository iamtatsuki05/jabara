import { BookOpen, ChartColumn, Check, Copy, Download, ExternalLink, FileText, FolderGit2, Info, Monitor, MonitorPlay, Moon, Play, Sun, TriangleAlert, X, type IconNode } from 'lucide'

/**
 * The site's one icon set, Lucide (ISC license). Each icon is drawn inline from its shape data at build time or by the
 * page's script, so it takes the colour of the text around it and costs no request.
 */
export const ICONS = {
  about: Info,
  book: BookOpen,
  chart: ChartColumn,
  check: Check,
  copy: Copy,
  cross: X,
  dark: Moon,
  design: FileText,
  download: Download,
  external: ExternalLink,
  light: Sun,
  play: Play,
  repository: FolderGit2,
  system: Monitor,
  video: MonitorPlay,
  warning: TriangleAlert,
} satisfies Record<string, IconNode>

export type IconName = keyof typeof ICONS

// The stroke is set here as well as in the stylesheet, so that an icon keeps its size and shape on a page whose
// stylesheet did not load (the demo opened from a file).
const ATTRS = {
  class: 'icon',
  viewBox: '0 0 24 24',
  width: '20',
  height: '20',
  fill: 'none',
  stroke: 'currentColor',
  'stroke-width': '2',
  'stroke-linecap': 'round',
  'stroke-linejoin': 'round',
  'aria-hidden': 'true',
  focusable: 'false',
}

/** An icon as an element. It is decorative: the text beside it, or the name of its control, says what it means. */
export function icon(name: IconName): SVGSVGElement {
  const ns = 'http://www.w3.org/2000/svg'
  const svg = document.createElementNS(ns, 'svg')
  for (const [k, v] of Object.entries(ATTRS)) svg.setAttribute(k, v)
  svg.classList.add(`icon-${name}`)
  for (const [tag, attrs] of ICONS[name]) {
    const child = document.createElementNS(ns, tag)
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined) child.setAttribute(k, String(v))
    svg.append(child)
  }
  return svg
}

/** The same icon as markup, for a page rendered at build time. */
export function iconMarkup(name: IconName): string {
  const attrs = (a: Record<string, string | number | undefined>) =>
    Object.entries(a)
      .filter(([, v]) => v !== undefined)
      .map(([k, v]) => ` ${k}="${v}"`)
      .join('')
  const children = ICONS[name].map(([tag, a]) => `<${tag}${attrs(a)}/>`).join('')
  return `<svg${attrs({ ...ATTRS, class: `icon icon-${name}` })}>${children}</svg>`
}
