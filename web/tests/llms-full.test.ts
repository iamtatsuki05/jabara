import { describe, expect, it } from 'vitest'
import { llmsFull } from '../src/llms-full'

const SITE = 'https://example.invalid/site/'
/** A reader over a few files, failing like a missing file does. */
const files = (map: Record<string, string>) => (path: string) => {
  if (!(path in map)) throw new Error('no such file')
  return map[path]
}
const index = '# Docs\n\nIntro.\n\n```{toctree}\n:maxdepth: 2\n\nguide/a\nref/b\n```\n'

describe('llmsFull', () => {
  it('joins the pages in toctree order, each under its URL, with included files in place', () => {
    const text = llmsFull(
      files({
        'docs/index.md': index,
        'docs/guide/a.md': '# A\n\n```{literalinclude} ../../examples/x.py\n:language: python\n```\n',
        'docs/ref/b.md': '# B\n\n```{include} ../_generated/b.md\n```\n',
        'examples/x.py': 'print(1)\n',
        'docs/_generated/b.md': 'Generated text.\n',
      }),
      SITE,
    )
    const sources = [...text.matchAll(/^Source: (\S+)$/gm)].map(([, url]) => url)
    expect(sources).toEqual([`${SITE}docs/`, `${SITE}docs/guide/a.html`, `${SITE}docs/ref/b.html`])
    expect(text).toContain('```python\nprint(1)\n```')
    expect(text).toContain('# B\n\nGenerated text.')
    expect(text).not.toContain('{toctree}')
  })

  it('fails on a file the build did not load and on an option it cannot apply', () => {
    const page = (body: string) => files({ 'docs/index.md': '```{toctree}\np\n```\n', 'docs/p.md': body, 'docs/x.py': '' })
    expect(() => llmsFull(page('```{include} missing.md\n```\n'), SITE)).toThrow('docs/missing.md')
    expect(() => llmsFull(page('```{literalinclude} x.py\n:lines: 2-3\n```\n'), SITE)).toThrow(':lines:')
  })
})
