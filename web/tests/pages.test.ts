import { readdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, inject, it } from 'vitest'
import { VERSION } from '../src/package-version'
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
    // paint, and every other script is a module that enhances the page. The JSON-LD block is data, which the browser
    // does not run (its type is no JavaScript type).
    const scripts = [...doc.querySelectorAll('script')]
    const data = scripts.filter((s) => s.type === 'application/ld+json')
    expect(data).toHaveLength(1)
    expect(JSON.parse(data[0].textContent!)['@context']).toBe('https://schema.org')
    const classic = scripts.filter((s) => s.type !== 'module' && !data.includes(s))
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
  const PAGES: Record<'index' | 'demo' | 'results' | 'about', string> = { index: '', demo: 'demo/', results: 'results/', about: 'about/' }
  /** The Astro pages: the rendered ones, and the Updates page, which the tests cannot render (it reads a collection). */
  const OWN = [...Object.values(PAGES), 'updates/']
  /** Whether a link leads away from the site's Astro pages: to the documentation, GitHub, or another host. */
  const leaves = (a: HTMLAnchorElement, page: string) => {
    const href = a.getAttribute('href')!
    if (href.startsWith('#')) return false
    const url = new URL(href, SITE + page)
    return !(url.href.startsWith(SITE) && OWN.includes(url.href.slice(SITE.length)))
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
    expect(stay.map((a) => a.textContent)).toEqual(['Skip to the content', 'Jabara', 'Demo', 'Results', 'About'])
    expect(stay.every((a) => !a.hasAttribute('target'))).toBe(true)
  })

  it('the project page, the demo and the About page open every link of their body in a new tab, their own pages included', () => {
    const body = [
      ...parse(inject('pages').index).querySelectorAll<HTMLAnchorElement>('main a'),
      ...parse(inject('pages').demo).querySelectorAll<HTMLAnchorElement>('main a, #from-file a'),
      ...parse(inject('pages').about).querySelectorAll<HTMLAnchorElement>('main a'),
    ]
    expect(body.length).toBeGreaterThanOrEqual(30)
    expect(body.filter((a) => !opensNewTab(a)).map((a) => a.getAttribute('href'))).toEqual([])
  })
})

describe('the About page as it is served, before any script runs', () => {
  const doc = parse(inject('pages').about)

  it('reads in order: one h1, then a section per h2, with the archive diagram described for screen readers', () => {
    expect(doc.querySelectorAll('h1')).toHaveLength(1)
    expect([...doc.querySelectorAll('main h2')].map((h) => h.textContent)).toEqual([
      'What Jabara does',
      'Why it exists',
      'How a checkpoint becomes an archive',
      'What the repository contains',
      'What Jabara does not do',
      'License',
      'How to cite Jabara',
      'Author and links',
    ])
    const svg = doc.querySelector('figure svg[role="img"]')!
    const label = svg.getAttribute('aria-labelledby')!.split(' ').map((id) => doc.getElementById(id)?.textContent ?? '')
    expect(label.join(' ')).toContain('.jbr archive')
  })

  it('gives the BibTeX entry in a code box, naming the repository and the version of the package', () => {
    const box = doc.querySelector<HTMLElement>('.code-box')!
    expect([box.querySelector('.code-lang')!.textContent, box.dataset.copy]).toEqual(['BibTeX', 'the BibTeX entry'])
    expect(box.querySelector('pre')!.textContent).toContain(`note         = {Version ${VERSION}, commit COMMIT}`)
    expect(box.querySelector('pre')!.textContent).toMatch(/^@misc\{okada2026jabara,[\s\S]*howpublished = \{\\url\{https:\/\/github\.com\/iamtatsuki05\/jabara\}\}/)
  })
})

describe('the text of every page', () => {
  // The work is not announced as a paper, so no page says one exists. CSS (tokens such as --color-paper) and the
  // attributes of the markup are not text a reader sees.
  it.each(['index', 'demo', 'results', 'about', 'updates', 'notFound'] as const)('%s: never says "paper"', (name) => {
    const doc = new DOMParser().parseFromString(inject('pages')[name], 'text/html')
    doc.querySelectorAll('style, script').forEach((n) => n.remove())
    const shown = [...doc.querySelectorAll('meta[content], [alt], [title], [aria-label], [placeholder]')].flatMap((n) =>
      ['content', 'alt', 'title', 'aria-label', 'placeholder'].map((a) => n.getAttribute(a) ?? ''),
    )
    const text = [doc.title, ...shown, doc.body.textContent].join('\n')
    expect(doc.body.textContent).toMatch(/\S/)
    expect(text).not.toMatch(/\bpapers?\b/i)
  })

  it('the update entries never say "paper"', () => {
    // A test renders the updates page without Astro's content store, so it shows no entry: read the entries themselves.
    const dir = resolve(import.meta.dirname, '..', 'src/content/updates')
    const entries = readdirSync(dir).filter((f) => f.endsWith('.md'))
    expect(entries.length).toBeGreaterThan(0)
    for (const f of entries) expect(readFileSync(resolve(dir, f), 'utf8'), f).not.toMatch(/\bpapers?\b/i)
  })
})
