import { describe, expect, inject, it } from 'vitest'
import { markNewTab } from '../src/new-tab'

describe('markNewTab', () => {
  it('writes a link exactly as NewTabLink.astro does, and leaves page anchors alone', () => {
    const marked = markNewTab('<p>See <a href="https://example.invalid/pull/2">#2</a> and <a href="#top">top</a>.</p>')
    expect(marked).toBe(`<p>See ${inject('pages').newTabLink} and <a href="#top">top</a>.</p>`)
  })
})
