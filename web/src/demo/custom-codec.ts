import { messageFor, type DemoError } from './errors'

/** The name the visitor's code runs under in the worker, and the name of the file the page saves. */
export const MODULE_FILE = 'my_codec.py'

/**
 * The modules a codec usually reaches for, each imported in the worker's Pyodide with no extra download: Pyodide
 * 314.0.8 ships lzma and bz2 in its standard library, and numpy and zstandard are loaded for the library itself.
 * The end-to-end test imports every one of them from the editor.
 */
export const MODULES = ['numpy', 'zlib', 'bz2', 'lzma', 'struct', 'zstandard'] as const

const STORAGE_KEY = 'jabara-demo-code'
const INDENT = '    '

/** The text the visitor left in the editor, or null. It only refills the editor; nothing runs it until a press. */
export function storedCode(): string | null {
  try {
    return localStorage.getItem(STORAGE_KEY)
  } catch {
    return null
  }
}

export function storeCode(text: string): void {
  try {
    localStorage.setItem(STORAGE_KEY, text)
  } catch {
    // Storage blocked or full: the text stays in the editor until the page closes.
  }
}

export interface Edit {
  text: string
  start: number
  end: number
}

/**
 * What Tab and Shift+Tab do to `text` with the selection from `start` to `end`. Tab with the caret or a selection
 * inside one line puts four spaces in its place; over several lines it indents each of them. Shift+Tab takes up to
 * four spaces from the start of each line the selection touches.
 */
export function indent(text: string, start: number, end: number, outdent: boolean): Edit {
  const from = text.lastIndexOf('\n', start - 1) + 1
  const multiline = text.slice(start, end).includes('\n')
  if (!outdent && !multiline) return { text: text.slice(0, start) + INDENT + text.slice(end), start: start + INDENT.length, end: start + INDENT.length }
  // A selection that ends at the start of a line leaves that line alone, as editors do.
  const lineEnd = end > start && text[end - 1] === '\n' ? end - 1 : end
  const to = text.indexOf('\n', lineEnd) < 0 ? text.length : text.indexOf('\n', lineEnd)
  const lines = text.slice(from, to).split('\n')
  const changed = lines.map((l) => (outdent ? l.slice(Math.min(l.length - l.trimStart().length, INDENT.length)) : INDENT + l))
  const firstShift = changed[0].length - lines[0].length
  const block = changed.join('\n')
  return {
    text: text.slice(0, from) + block + text.slice(to),
    start: Math.max(from, start + firstShift),
    end: end + (block.length - (to - from)),
  }
}

/**
 * Replace the whole text of `area` so that the browser's undo can bring the old text back. `execCommand` is the only
 * way to put a change on a textarea's undo stack; where it does nothing, the text is set and an `input` event sent.
 */
function replace(area: HTMLTextAreaElement, edit: Edit): void {
  area.focus()
  area.setSelectionRange(0, area.value.length)
  if (!document.execCommand('insertText', false, edit.text) || area.value !== edit.text) {
    area.value = edit.text
    area.dispatchEvent(new Event('input', { bubbles: true }))
  }
  area.setSelectionRange(edit.start, edit.end)
}

/**
 * The editor: a textarea with a column of line numbers and a line count. Tab indents and Shift+Tab outdents; Escape
 * then Tab leaves the editor, so the keyboard is never trapped in it. Every change is kept in this browser.
 */
export function editor(area: HTMLTextAreaElement, gutter: HTMLElement, count: HTMLElement, example: string): { mark(line: number | null): void } {
  area.value = storedCode() ?? example
  let leave = false
  let marked: number | null = null
  let drawn = ''
  const draw = () => {
    const n = area.value.split('\n').length
    // Redrawn only when the number of lines or the marked line changes, not on every key.
    if (drawn === `${n}|${marked}`) return
    drawn = `${n}|${marked}`
    count.textContent = `${n} line${n === 1 ? '' : 's'}`
    gutter.replaceChildren(
      ...Array.from({ length: n }, (_, i) => {
        const span = document.createElement('span')
        span.textContent = String(i + 1)
        if (i + 1 === marked) span.className = 'bad'
        return span
      }),
    )
    gutter.scrollTop = area.scrollTop
  }
  area.addEventListener('input', () => {
    storeCode(area.value)
    draw()
  })
  area.addEventListener('scroll', () => (gutter.scrollTop = area.scrollTop))
  area.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      leave = true
      return
    }
    const tab = e.key === 'Tab' && !e.altKey && !e.ctrlKey && !e.metaKey
    if (tab && !leave) {
      e.preventDefault()
      const edit = indent(area.value, area.selectionStart, area.selectionEnd, e.shiftKey)
      replace(area, edit)
    }
    leave = false
  })
  draw()
  return {
    mark(line) {
      if (line === marked) return
      marked = line
      draw()
    },
  }
}

/** Put the example back in the editor; the browser's undo brings the visitor's text back. */
export function loadExample(area: HTMLTextAreaElement, example: string): void {
  replace(area, { text: example, start: 0, end: 0 })
  area.scrollTop = 0
}

/** Save the editor's text as `my_codec.py`. The file is made in this browser; nothing is sent anywhere. */
export function download(text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/x-python' }))
  const a = Object.assign(document.createElement('a'), { href: url, download: MODULE_FILE })
  document.body.append(a)
  a.click()
  a.remove()
  // Revoked on the next task, after the browser has started the download.
  setTimeout(() => URL.revokeObjectURL(url))
}

/** The error of the visitor's code under the editor: the message, and the traceback trimmed to that code. */
export function renderCodeError(box: HTMLElement, error: DemoError | null): void {
  box.hidden = error === null
  if (error === null) return
  const { title, hint } = messageFor(error)
  const head = Object.assign(document.createElement('p'), { className: 'code-error-title' })
  head.append(Object.assign(document.createElement('strong'), { textContent: title }), ' ', hint)
  const parts: HTMLElement[] = [head]
  // A traceback keeps its lines and indents in a block of its own; an id or a class name is one line of text.
  if (error.detail.includes('\n')) {
    const pre = document.createElement('pre')
    pre.tabIndex = 0
    pre.translate = false
    pre.append(Object.assign(document.createElement('code'), { textContent: error.detail }))
    parts.push(pre)
  } else if (error.detail) {
    const line = Object.assign(document.createElement('p'), { className: 'detail' })
    line.append(Object.assign(document.createElement('code'), { textContent: error.detail, translate: false }))
    parts.push(line)
  }
  box.replaceChildren(...parts)
}

/** Tag each row of the chart that is one of the visitor's codecs, so that it reads as theirs. */
export function markVisitorRows(root: HTMLElement, ids: ReadonlySet<string>): void {
  for (const li of root.querySelectorAll<HTMLElement>('li[data-candidate]')) {
    if (!ids.has(li.dataset.candidate!) || li.querySelector('.yours')) continue
    li.classList.add('visitor')
    li.querySelector('.bar-name')!.append(Object.assign(document.createElement('small'), { className: 'yours', textContent: 'your code' }))
  }
}
