import { describe, expect, inject, it } from 'vitest'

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
    // The only script enhances the page; nothing on it is filled in after load.
    expect([...doc.querySelectorAll('script')].every((s) => s.type === 'module')).toBe(true)
  })
})
