import { icon } from './icons'

/**
 * The project page's two enhancements. Without them the page reads the same: every code block shows, and every
 * extension point shows under its own heading.
 */

/**
 * An icon button in the head of every code box (`[data-copy]`) that copies the box's code. The head keeps its height
 * without the button, so the button moves nothing when the script adds it.
 */
export function enhanceCode(root: ParentNode): void {
  for (const box of root.querySelectorAll<HTMLElement>('[data-copy]')) {
    const pre = box.querySelector('pre')
    const head = box.querySelector('.code-head')
    if (!pre || !head) continue
    const status = Object.assign(document.createElement('span'), { className: 'code-status' })
    status.setAttribute('role', 'status')
    const button = Object.assign(document.createElement('button'), { type: 'button', className: 'copy', title: 'Copy' })
    // Several boxes on a page each have a button: its name says which block it copies.
    button.setAttribute('aria-label', `Copy ${box.dataset.copy}`)
    button.append(icon('copy'), icon('check'), icon('cross'))
    head.append(status, button)
    let reset = 0
    button.onclick = async () => {
      let copied = true
      try {
        await navigator.clipboard.writeText(pre.textContent ?? '')
      } catch {
        copied = false
      }
      button.dataset.state = copied ? 'copied' : 'failed'
      status.textContent = copied ? 'Copied' : 'Not copied: select the text instead'
      clearTimeout(reset)
      reset = window.setTimeout(() => {
        delete button.dataset.state
        status.textContent = ''
      }, 2000)
    }
  }
}

/** Turn a `[data-tabs]` box into tabs: one panel at a time, chosen with a click or the arrow, Home, and End keys. */
export function enhanceTabs(root: ParentNode): void {
  for (const box of root.querySelectorAll<HTMLElement>('[data-tabs]')) {
    const list = box.querySelector<HTMLElement>('[role="tablist"]')
    if (!list) continue
    const tabs = [...list.querySelectorAll<HTMLButtonElement>('[role="tab"]')]
    const panel = (tab: HTMLElement) => document.getElementById(tab.getAttribute('aria-controls')!)!
    const select = (chosen: HTMLButtonElement, focus: boolean) => {
      for (const tab of tabs) {
        const on = tab === chosen
        tab.setAttribute('aria-selected', String(on))
        tab.tabIndex = on ? 0 : -1
        // until-found: the browser's find still reaches a hidden panel and fires beforematch, which selects its tab.
        if (on) panel(tab).removeAttribute('hidden')
        else panel(tab).setAttribute('hidden', 'until-found')
      }
      if (focus) chosen.focus()
    }
    for (const tab of tabs) {
      tab.onclick = () => select(tab, false)
      tab.onkeydown = (e) => {
        const i = tabs.indexOf(tab)
        const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key]
        if (next === undefined) return
        e.preventDefault()
        select(tabs[(next + tabs.length) % tabs.length], true)
      }
    }
    for (const tab of tabs) {
      const p = panel(tab)
      p.setAttribute('role', 'tabpanel')
      p.setAttribute('aria-labelledby', tab.id)
      p.addEventListener('beforematch', () => select(tab, false))
    }
    list.hidden = false
    box.classList.add('ready')
    select(tabs.find((t) => t.getAttribute('aria-selected') === 'true') ?? tabs[0], false)
  }
}
