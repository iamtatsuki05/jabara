import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, inject, it } from 'vitest'
import { declarations, hex, token } from './contrast'

const parse = (html: string) => new DOMParser().parseFromString(html, 'text/html')

describe('the project page as it is served, before any script runs', () => {
  const doc = parse(inject('pages').index)

  it('carries the generated install lines, the three samples and the codec table in its HTML', () => {
    expect(doc.querySelectorAll('pre')).toHaveLength(4)
    expect(doc.querySelector('.install pre')!.textContent).toContain('pip install .')
    expect(doc.querySelectorAll('#codecs tbody tr')).toHaveLength(8)
    for (const name of ['custom_codec', 'custom_assigner', 'custom_schema']) expect(doc.body.textContent).toContain(`examples/extend/${name}.py`)
  })

  it('shows every extension point under its own heading; only the script turns them into tabs', () => {
    const panels = [...doc.querySelectorAll('.panel')]
    expect(panels.map((p) => p.querySelector('h3')!.textContent)).toEqual(['Codec', 'Assigner', 'State schema'])
    expect(panels.every((p) => !p.hasAttribute('hidden'))).toBe(true)
    expect(doc.querySelector('[role="tablist"]')!.hasAttribute('hidden')).toBe(true)
    // Nothing on the page is filled in after load: the one classic script sets the theme in the head before the first
    // paint, and every other script is a module that enhances the page.
    const scripts = [...doc.querySelectorAll('script')]
    const classic = scripts.filter((s) => s.type !== 'module')
    expect(classic).toHaveLength(1)
    expect(classic[0].parentElement).toBe(doc.head)
    expect(classic[0].textContent).toContain('jabara-theme')
  })
})

const generated = readFileSync(resolve(import.meta.dirname, '..', 'index.html'), 'utf8')
/** The text of the code block in one generated block of web/index.html, as the browser reads it. */
const source = (name: string) => parse(generated.match(new RegExp(`<!-- generated:${name} -->([\\s\\S]*?)<!-- /generated`))![1]).querySelector('pre')!.textContent

describe('the code blocks of the project page', () => {
  const doc = parse(inject('pages').index)
  const boxes = [...doc.querySelectorAll<HTMLElement>('.code-box')]

  it('hold the generated code character for character, highlighted at build time', () => {
    const texts = boxes.map((b) => b.querySelector('pre')!.textContent)
    expect(texts).toEqual(['install', 'custom_codec', 'custom_assigner', 'custom_schema'].map(source))
    for (const box of boxes) {
      const colours = new Set([...box.querySelectorAll<HTMLElement>('pre span[style]')].map((s) => s.style.color))
      expect(colours.size, box.dataset.copy).toBeGreaterThanOrEqual(2)
      expect([...colours].every((c) => c.startsWith('var(--'))).toBe(true)
    }
    const python = boxes[1].querySelector('pre')!
    for (const token of ['syntax-keyword', 'syntax-string', 'syntax-function', 'syntax-type', 'syntax-constant']) {
      expect(python.innerHTML, token).toContain(`var(--${token})`)
    }
  })

  it('name their language and what the copy button copies', () => {
    expect(boxes.map((b) => [b.querySelector('.code-lang')!.textContent, b.dataset.copy])).toEqual([
      ['Shell', 'the install commands'],
      ['Python', 'the codec sample'],
      ['Python', 'the assigner sample'],
      ['Python', 'the state schema sample'],
    ])
  })
})

describe('the head and the header of every page', () => {
  const tokens = declarations(readFileSync(resolve(import.meta.dirname, '..', 'src/style.css'), 'utf8'))

  it.each(['index', 'demo', 'results'] as const)('%s: a theme-color per scheme in the paper of that theme, and a theme switch', (name) => {
    const doc = parse(inject('pages')[name])
    const metas = [...doc.querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]')]
    expect(metas.map((m) => [m.dataset.scheme, m.content])).toEqual([
      ['light', hex(token(tokens, 'color-paper', 'light'))],
      ['dark', hex(token(tokens, 'color-paper', 'dark'))],
    ])
    const choices = [...doc.querySelectorAll<HTMLInputElement>('.theme-switch input[name="theme"]')]
    expect(choices.map((c) => [c.value, c.closest('label')!.textContent!.trim(), c.checked])).toEqual([
      ['system', 'Match the system', true],
      ['light', 'Light', false],
      ['dark', 'Dark', false],
    ])
    // Every icon is decorative: the text beside it, or its control's name, says what it means.
    expect([...doc.querySelectorAll('svg.icon')].every((svg) => svg.getAttribute('aria-hidden') === 'true')).toBe(true)
  })
})

describe('links that open in a new tab', () => {
  const SITE = 'https://iamtatsuki05.github.io/jabara/'
  const PAGES: Record<'index' | 'demo' | 'results', string> = { index: '', demo: 'demo/', results: 'results/' }
  /** Whether a link leads away from the site's Astro pages: to the documentation, GitHub, or another host. */
  const leaves = (a: HTMLAnchorElement, page: string) => {
    const href = a.getAttribute('href')!
    if (href.startsWith('#')) return false
    const url = new URL(href, SITE + page)
    return !(url.href.startsWith(SITE) && Object.values(PAGES).includes(url.href.slice(SITE.length)))
  }
  const opensNewTab = (a: HTMLAnchorElement) =>
    a.target === '_blank' &&
    a.rel.split(' ').includes('noopener') &&
    a.getAttribute('aria-describedby') === 'new-tab-hint' &&
    a.querySelector('svg.icon-external') !== null

  it.each(Object.keys(PAGES) as (keyof typeof PAGES)[])('%s: every link that leaves the Astro pages opens in a new tab and says so', (name) => {
    const doc = parse(inject('pages')[name])
    const away = [...doc.querySelectorAll('a')].filter((a) => leaves(a, PAGES[name]))
    expect(away.length).toBeGreaterThan(0)
    expect(away.filter((a) => !opensNewTab(a)).map((a) => a.getAttribute('href'))).toEqual([])
    expect(doc.getElementById('new-tab-hint')!.textContent).toBe('Opens in a new tab')
    // Moving between the Astro pages, from the header, the brand or the skip link, stays in the tab.
    const stay = [...doc.querySelectorAll<HTMLAnchorElement>('.site-head a, .skip')].filter((a) => !leaves(a, PAGES[name]))
    expect(stay.map((a) => a.textContent)).toEqual(['Skip to the content', 'Jabara', 'Demo', 'Results'])
    expect(stay.every((a) => !a.hasAttribute('target'))).toBe(true)
  })

  it('the project page and the demo open every link of their body in a new tab, their own pages included', () => {
    const body = [
      ...parse(inject('pages').index).querySelectorAll<HTMLAnchorElement>('main a'),
      ...parse(inject('pages').demo).querySelectorAll<HTMLAnchorElement>('main a, #from-file a'),
    ]
    expect(body.length).toBeGreaterThanOrEqual(8)
    expect(body.filter((a) => !opensNewTab(a)).map((a) => a.getAttribute('href'))).toEqual([])
  })
})
