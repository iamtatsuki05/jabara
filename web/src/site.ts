/**
 * The project page's two enhancements. Without them the page reads the same: every code block shows, and every
 * extension point shows under its own heading.
 */

/**
 * A Copy button on every code block inside a `[data-copy]` container: in the container's `[data-copy-slot]` when it
 * has one, otherwise on a row of its own above the block.
 */
export function enhanceCode(root: ParentNode): void {
  for (const pre of root.querySelectorAll<HTMLPreElement>('[data-copy] pre')) {
    const container = pre.closest<HTMLElement>('[data-copy]')
    const slot = container?.querySelector('[data-copy-slot]')
    const box = document.createElement('div')
    box.className = 'code'
    pre.replaceWith(box)
    const button = document.createElement('button')
    button.type = 'button'
    button.className = 'copy'
    // Several blocks on a page each have a Copy button: a hidden part of the label names the block, as `data-copy`
    // says it, and only the visible word changes when the copy is done.
    const word = document.createTextNode('Copy')
    button.append(word)
    if (container?.dataset.copy) button.append(Object.assign(document.createElement('span'), { className: 'sr-only', textContent: ` ${container.dataset.copy}` }))
    const status = document.createElement('span')
    status.className = 'sr-only'
    status.setAttribute('role', 'status')
    if (slot) slot.append(button)
    else box.append(button)
    box.append(pre, status)
    let reset = 0
    button.onclick = async () => {
      let text = 'Copied'
      try {
        await navigator.clipboard.writeText(pre.textContent ?? '')
      } catch {
        text = 'Copy failed'
      }
      word.data = text
      status.textContent = text === 'Copied' ? 'Copied to the clipboard.' : 'The browser did not allow copying. Select the text instead.'
      clearTimeout(reset)
      reset = window.setTimeout(() => {
        word.data = 'Copy'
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
