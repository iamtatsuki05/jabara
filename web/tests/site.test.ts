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
  <div class="code-box" data-copy="the install commands">
    <div class="code-head"><span class="code-lang">Shell</span></div>
    <pre><code><span class="line">pip install .</span>
<span class="line">jabara --help</span></code></pre>
  </div>`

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
  const button = () => document.querySelector<HTMLButtonElement>('.code-head button')!

  it('is an icon button in the head of its box, named for the block it copies', () => {
    enhanceCode(document)
    expect(button().getAttribute('aria-label')).toBe('Copy the install commands')
    expect(button().textContent).toBe('')
    expect(button().querySelectorAll('svg[aria-hidden="true"]')).toHaveLength(3)
  })

  it('copies the text of its code block and says so, then returns to its first state', async () => {
    vi.useFakeTimers()
    const writeText = vi.fn(async () => {})
    vi.stubGlobal('navigator', { clipboard: { writeText } })
    enhanceCode(document)
    button().click()
    await vi.waitFor(() => expect(button().dataset.state).toBe('copied'))
    expect(writeText).toHaveBeenCalledWith('pip install .\njabara --help')
    expect(document.querySelector('.code-head [role="status"]')!.textContent).toBe('Copied')
    vi.advanceTimersByTime(2000)
    expect(button().dataset.state).toBeUndefined()
    expect(document.querySelector('.code-head [role="status"]')!.textContent).toBe('')
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('says when the browser refuses', async () => {
    vi.stubGlobal('navigator', { clipboard: { writeText: async () => Promise.reject(new Error('denied')) } })
    enhanceCode(document)
    button().click()
    await vi.waitFor(() => expect(button().dataset.state).toBe('failed'))
    expect(document.querySelector('.code-head [role="status"]')!.textContent).toBe('Not copied: select the text instead')
    vi.unstubAllGlobals()
  })
})
