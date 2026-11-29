import { beforeEach, describe, expect, it, vi } from 'vitest'
import { enhanceCode, enhanceTabs } from '../src/site'

const page = `
  <div data-tabs>
    <div role="tablist" hidden>
      <button role="tab" id="tab-a" aria-controls="panel-a" aria-selected="true">A</button>
      <button role="tab" id="tab-b" aria-controls="panel-b" aria-selected="false">B</button>
      <button role="tab" id="tab-c" aria-controls="panel-c" aria-selected="false">C</button>
    </div>
    <div id="panel-a">a</div>
    <div id="panel-b">b</div>
    <div id="panel-c">c</div>
  </div>
  <div data-copy="the install commands"><pre><code>pip install .</code></pre></div>`

const shown = () => ['a', 'b', 'c'].filter((x) => !document.getElementById(`panel-${x}`)!.hasAttribute('hidden'))
const key = (id: string, k: string) => document.getElementById(id)!.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }))

beforeEach(() => {
  document.body.innerHTML = page
})

describe('the extension points as tabs', () => {
  it('shows every panel until the script runs, then the selected one only', () => {
    expect(shown()).toEqual(['a', 'b', 'c'])
    enhanceTabs(document)
    expect(document.querySelector<HTMLElement>('[role="tablist"]')!.hidden).toBe(false)
    expect(shown()).toEqual(['a'])
    expect(document.getElementById('panel-a')!.getAttribute('aria-labelledby')).toBe('tab-a')
    // The browser's find still reaches a hidden panel, and finding text in it selects its tab.
    expect(document.getElementById('panel-b')!.getAttribute('hidden')).toBe('until-found')
    document.getElementById('panel-b')!.dispatchEvent(new Event('beforematch'))
    expect(shown()).toEqual(['b'])
  })

  it('moves with the arrow, Home and End keys, and takes focus with the selection', () => {
    enhanceTabs(document)
    key('tab-a', 'ArrowRight')
    expect(shown()).toEqual(['b'])
    expect(document.activeElement?.id).toBe('tab-b')
    key('tab-b', 'End')
    expect(shown()).toEqual(['c'])
    key('tab-c', 'ArrowRight')
    expect(shown()).toEqual(['a'])
    key('tab-a', 'ArrowLeft')
    expect(shown()).toEqual(['c'])
    key('tab-c', 'Home')
    expect(shown()).toEqual(['a'])
    expect([...document.querySelectorAll<HTMLElement>('[role="tab"]')].map((t) => t.tabIndex)).toEqual([0, -1, -1])
  })

  it('selects a tab on a click', () => {
    enhanceTabs(document)
    document.getElementById('tab-b')!.click()
    expect(shown()).toEqual(['b'])
    expect(document.getElementById('tab-b')!.getAttribute('aria-selected')).toBe('true')
  })
})

describe('the copy button', () => {
  it('copies the text of its code block and says so', async () => {
    const writeText = vi.fn(async () => {})
    vi.stubGlobal('navigator', { clipboard: { writeText } })
    enhanceCode(document)
    const button = document.querySelector<HTMLButtonElement>('[data-copy] button')!
    button.click()
    await vi.waitFor(() => expect(button.firstChild!.textContent).toBe('Copied'))
    expect(writeText).toHaveBeenCalledWith('pip install .')
    expect(document.querySelector('[data-copy] [role="status"]')!.textContent).toBe('Copied to the clipboard.')
    expect(button.textContent).toBe('Copied the install commands')
    vi.unstubAllGlobals()
  })

  it('says when the browser refuses', async () => {
    vi.stubGlobal('navigator', { clipboard: { writeText: async () => Promise.reject(new Error('denied')) } })
    enhanceCode(document)
    const button = document.querySelector<HTMLButtonElement>('[data-copy] button')!
    button.click()
    await vi.waitFor(() => expect(button.firstChild!.textContent).toBe('Copy failed'))
    vi.unstubAllGlobals()
  })
})

describe('the copy button in a slot', () => {
  it('goes into the slot the container names, not above the block', () => {
    document.body.innerHTML = '<div data-copy><div data-copy-slot><h2>Install</h2></div><pre><code>pip install .</code></pre></div>'
    enhanceCode(document)
    expect(document.querySelector('[data-copy-slot] button.copy')).not.toBeNull()
    expect(document.querySelector('.code > button')).toBeNull()
  })
})
