/**
 * Resolve the colour tokens of src/style.css for one theme and measure WCAG contrast between them. The tokens are
 * declared once on :root, each as light-dark(<light>, <dark>) or as a var() of another token.
 */

export type Theme = 'light' | 'dark'
type Rgb = [number, number, number]

/** The custom properties declared in the first :root block of `css`, unresolved. */
export function declarations(css: string): Map<string, string> {
  const start = css.indexOf(':root {')
  const body = css.slice(start, css.indexOf('\n}', start))
  return new Map([...body.matchAll(/--([\w-]+):\s*([^;]+);/g)].map(([, name, value]) => [name, value.trim()]))
}

/** Split `text` at its commas that are not inside parentheses. */
function args(text: string): string[] {
  const out: string[] = []
  let depth = 0
  let from = 0
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '(') depth++
    else if (text[i] === ')') depth--
    else if (text[i] === ',' && depth === 0) {
      out.push(text.slice(from, i).trim())
      from = i + 1
    }
  }
  return [...out, text.slice(from).trim()]
}

/** The colour literal a token stands for in `theme`, following var() and light-dark(). */
export function token(tokens: Map<string, string>, name: string, theme: Theme): string {
  const value = tokens.get(name)
  if (value === undefined) throw new Error(`no token --${name}`)
  return resolveValue(tokens, value, theme)
}

function resolveValue(tokens: Map<string, string>, value: string, theme: Theme): string {
  const ref = value.match(/^var\(--([\w-]+)\)$/)
  if (ref) return token(tokens, ref[1], theme)
  const pair = value.match(/^light-dark\(([\s\S]*)\)$/)
  if (pair) {
    const [light, dark] = args(pair[1])
    return resolveValue(tokens, theme === 'light' ? light : dark, theme)
  }
  return value
}

const linear = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)
const clip = (c: number) => Math.min(1, Math.max(0, c))

/** Linear sRGB, clipped to the gamut, of an opaque `oklch(L% C H)` or `#rrggbb` colour. */
export function rgb(color: string): Rgb {
  const hex = color.match(/^#([0-9a-f]{6})$/i)
  if (hex) return [0, 2, 4].map((i) => linear(parseInt(hex[1].slice(i, i + 2), 16) / 255)) as Rgb
  const m = color.match(/^oklch\(([\d.]+)%\s+([\d.]+)\s+([\d.]+)\)$/)
  if (!m) throw new Error(`not an opaque oklch() or hex colour: ${color}`)
  const [l, c, h] = [Number(m[1]) / 100, Number(m[2]), (Number(m[3]) * Math.PI) / 180]
  const [a, b] = [c * Math.cos(h), c * Math.sin(h)]
  const l_ = (l + 0.3963377774 * a + 0.2158037573 * b) ** 3
  const m_ = (l - 0.1055613458 * a - 0.0638541728 * b) ** 3
  const s_ = (l - 0.0894841775 * a - 1.291485548 * b) ** 3
  return [
    4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
    -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
    -0.0041960863 * l_ - 0.7034186147 * m_ + 1.707614701 * s_,
  ].map(clip) as Rgb
}

const luminance = ([r, g, b]: Rgb) => 0.2126 * r + 0.7152 * g + 0.0722 * b

/** The WCAG 2 contrast ratio of two opaque colours. */
export function contrast(a: string, b: string): number {
  const [x, y] = [luminance(rgb(a)), luminance(rgb(b))].sort((p, q) => q - p)
  return (x + 0.05) / (y + 0.05)
}

/** `#rrggbb` of an opaque colour, for a place that takes no CSS colour function, such as a theme-color meta. */
export function hex(color: string): string {
  const encode = (c: number) => Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055))
  return `#${rgb(color).map((c) => encode(c).toString(16).padStart(2, '0')).join('')}`
}

const TEXT = 4.5
const UI = 3

/** Every foreground the stylesheet sets on a background, as [foreground, background, minimum ratio]. */
export const PAIRS: [string, string, number][] = [
  // Body text, secondary text and notes on the page, its wells and the cards.
  ...['color-ink', 'color-ink-2', 'color-muted'].flatMap((fg) =>
    ['color-paper', 'color-paper-2', 'color-plate', 'color-code', 'color-accent-soft'].map((bg): [string, string, number] => [fg, bg, TEXT]),
  ),
  ['color-accent', 'color-paper', TEXT],
  ['color-accent', 'color-plate', TEXT],
  ['color-accent', 'color-accent-soft', TEXT],
  ['color-accent-ink', 'color-accent', TEXT],
  ['color-paper', 'color-ink', TEXT],
  ['color-paper', 'color-ink-2', TEXT],
  ['band-ink', 'band', TEXT],
  ['color-good', 'color-good-soft', TEXT],
  ['color-warn', 'color-warn-soft', TEXT],
  ['color-bad', 'color-bad-soft', TEXT],
  ['color-bad', 'color-paper', TEXT],
  ['color-bad', 'color-plate', TEXT],
  ['color-ink', 'color-good-soft', TEXT],
  ['color-ink', 'color-warn-soft', TEXT],
  ['color-ink', 'color-bad-soft', TEXT],
  ['color-ink-2', 'color-good-soft', TEXT],
  ['color-ink-2', 'color-warn-soft', TEXT],
  ['color-ink-2', 'color-bad-soft', TEXT],
  ['color-plate', 'color-bad', UI],
  ['color-good-soft', 'color-good', UI],
  ['color-bad-soft', 'color-bad', UI],
  ['color-warn-soft', 'color-warn', UI],
  // The end segments of the archive in the About page's diagram.
  ['color-ink', 'color-paper-3', TEXT],
  // The labels inside the parts of a checkpoint.
  ...[1, 2, 3, 4, 5, 6].map((n): [string, string, number] => [`on-role-${n}`, `role-${n}`, TEXT]),
  // Code: the text of every token kind, the label in the head of the box, and the copy button and its states.
  ...['code-ink', 'code-muted', 'syntax-keyword', 'syntax-string', 'syntax-constant', 'syntax-function', 'syntax-type', 'syntax-comment'].map(
    (fg): [string, string, number] => [fg, 'code-bg', TEXT],
  ),
  ['code-good', 'code-bg', TEXT],
  ['code-bad', 'code-bg', TEXT],
  // Edges of controls, the focus ring and the marks of selected state, on every surface they sit on.
  ...['color-paper', 'color-paper-2', 'color-plate'].flatMap((bg): [string, string, number][] => [
    ['color-edge', bg, UI],
    ['color-focus', bg, UI],
    ['color-accent', bg, UI],
  ]),
  ['band-ink', 'band', UI],
]
