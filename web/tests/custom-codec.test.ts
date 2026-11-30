import { afterEach, describe, expect, inject, it, vi } from 'vitest'
import { CODE_SECONDS } from '../src/demo/config'
import { editor, indent, MODULES, markVisitorRows, renderCodeError, storedCode, storeCode } from '../src/demo/custom-codec'
import { EXAMPLE_CODEC } from '../src/demo/example-codec.generated'
import { summarize } from '../src/demo/summary'
import { chart } from '../src/demo/view'
import { environment } from './fixtures'

describe('the example in the editor', () => {
  it('is the codec class of examples/extend/custom_codec.py with the imports it uses, and not the self-test', () => {
    expect(EXAMPLE_CODEC).toMatch(/^"""A codec: /)
    expect(EXAMPLE_CODEC).toContain('@register_codec\nclass ByteGroupLzma(Codec):')
    expect(EXAMPLE_CODEC).toContain('import lzma\nimport struct\n\nimport numpy as np\n\nfrom jabara.codecs import Codec, register_codec\nfrom jabara.types import TensorMeta\n')
    for (const unused of ['tempfile', 'write_archive', 'UniformAssigner', 'TensorRecord', 'weights =']) expect(EXAMPLE_CODEC).not.toContain(unused)
  })
})

describe('Tab in the editor', () => {
  const at = (text: string) => {
    const start = text.indexOf('[')
    const end = text.indexOf(']') - 1
    return { text: text.replace('[', '').replace(']', ''), start, end }
  }
  const show = (e: { text: string; start: number; end: number }) => `${e.text.slice(0, e.start)}[${e.text.slice(e.start, e.end)}]${e.text.slice(e.end)}`
  const tab = (marked: string, outdent = false) => {
    const { text, start, end } = at(marked)
    return show(indent(text, start, end, outdent))
  }

  it('puts four spaces in place of the caret or a selection inside one line', () => {
    expect(tab('def f():\n[]return 1')).toBe('def f():\n    []return 1')
    expect(tab('x = [abc]')).toBe('x =     []')
  })
  it('indents every line a selection touches, and keeps them selected', () => {
    expect(tab('a\n[b\nc]\nd')).toBe('a\n    [b\n    c]\nd')
  })
  it('leaves the line alone that a selection ends at the start of', () => {
    expect(tab('[a\n]b')).toBe('    [a\n]b')
  })
  it('outdents by up to four spaces with Shift', () => {
    expect(tab('        [x] = 1', true)).toBe('    [x] = 1')
    expect(tab('  []x', true)).toBe('[]x')
    expect(tab('[    a\n  b]\nc', true)).toBe('[a\nb]\nc')
    expect(tab('[]x', true)).toBe('[]x')
  })
})

describe('the stored code', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    localStorage.clear()
  })

  it('refills the editor on the next visit, and the example fills it on the first', () => {
    const area = document.createElement('textarea')
    const parts = () => [area, document.createElement('div'), document.createElement('span')] as const
    editor(...parts(), 'example')
    expect(area.value).toBe('example')
    storeCode('mine = 1\n')
    editor(...parts(), 'example')
    expect(area.value).toBe('mine = 1\n')
  })
  it('keeps the text of every change', () => {
    const area = document.createElement('textarea')
    const count = document.createElement('span')
    editor(area, document.createElement('div'), count, 'a\nb')
    expect(count.textContent).toBe('2 lines')
    area.value = 'a\nb\nc'
    area.dispatchEvent(new Event('input'))
    expect(storedCode()).toBe('a\nb\nc')
    expect(count.textContent).toBe('3 lines')
  })
  it('works without storage, as in a private window that blocks it', () => {
    vi.stubGlobal('localStorage', {
      getItem: () => {
        throw new DOMException('denied', 'SecurityError')
      },
      setItem: () => {
        throw new DOMException('denied', 'SecurityError')
      },
    })
    expect(storedCode()).toBeNull()
    expect(() => storeCode('x')).not.toThrow()
  })
  it('numbers the lines and marks the one an error points at', () => {
    const area = document.createElement('textarea')
    const gutter = document.createElement('div')
    const { mark } = editor(area, gutter, document.createElement('span'), 'a\nb\nc')
    expect([...gutter.children].map((s) => s.textContent)).toEqual(['1', '2', '3'])
    mark(2)
    expect(gutter.querySelector('.bad')!.textContent).toBe('2')
    mark(null)
    expect(gutter.querySelector('.bad')).toBeNull()
  })
})

describe('an error of the visitor’s code', () => {
  it('shows the message and the trimmed traceback as text, never as markup', () => {
    const box = document.createElement('div')
    const detail = 'Traceback (most recent call last):\n  File "my_codec.py", line 2, in <module>\n    <img src=x onerror=alert(1)>\nSyntaxError: x'
    renderCodeError(box, { code: 'codec-raised', detail, line: 2 })
    expect(box.hidden).toBe(false)
    expect(box.querySelector('strong')!.textContent).toBe('Your code raised an exception.')
    expect(box.querySelector('pre')!.textContent).toBe(detail)
    expect(box.querySelector('img')).toBeNull()
    renderCodeError(box, null)
    expect(box.hidden).toBe(true)
  })
  it('names the time limit', () => {
    const box = document.createElement('div')
    renderCodeError(box, { code: 'codec-timeout', detail: '' })
    expect(box.textContent).toContain(`more than ${CODE_SECONDS} s`)
    expect(box.querySelector('pre')).toBeNull()
  })
  it('puts a one-line detail, such as an id, in the text', () => {
    const box = document.createElement('div')
    renderCodeError(box, { code: 'codec-needs-base', detail: 'mine-delta/1' })
    expect(box.querySelector('pre')).toBeNull()
    expect(box.querySelector('.detail code')!.textContent).toBe('mine-delta/1')
  })
})

describe("the visitor's codecs in the chart", () => {
  const row = (candidate: string, role: string, extra = {}) => ({
    candidate,
    role,
    codecs: [],
    raw_bytes: 100,
    stored_bytes: 50,
    encode_seconds: 1,
    encode_seconds_all: [1],
    decode_seconds: 1,
    decode_seconds_all: [1],
    decode_error: null,
    lossless: true,
    needs_base: false,
    check_decode: false,
    bit_exact: true,
    max_abs_err: 0,
    fallback_tensors: 0,
    ...extra,
  })
  const failed = { decode_error: 'blocks.0.w chunk 0: checksum mismatch', decode_seconds: null, decode_seconds_all: null, bit_exact: false, max_abs_err: null }
  const s = summarize({ bench: 1, environment, rows: [row('zstd/1', 'weight'), row('broken/1', 'weight', failed)] })
  const root = chart(
    s.codecs.map((c) => ({ candidate: c.candidate, group: c.group, result: c })),
    ['weight'],
    null,
  )
  markVisitorRows(root, new Set(['broken/1']))

  it('sit beside the built-in ones, by their id, marked as the visitor’s', () => {
    expect([...root.querySelectorAll<HTMLElement>('li')].map((li) => li.dataset.candidate)).toEqual(['zstd/1', 'broken/1'])
    expect(root.querySelector('li[data-candidate="broken/1"] .bar-name')!.textContent).toBe('broken/1your code')
    expect(root.querySelector('li[data-candidate="zstd/1"] .yours')).toBeNull()
  })
  it('show a lossless codec that does not round-trip as failed, with the role and the tensor', () => {
    expect(root.querySelector('li[data-candidate="broken/1"] .chip')!.textContent).toBe('Decode failedweights, tensor blocks.0.w chunk 0: checksum mismatch')
  })
})

describe('the codec part of the demo page as it is served', () => {
  const doc = new DOMParser().parseFromString(inject('pages').demo, 'text/html')

  it('labels the editor and describes it by the contract and the keys', () => {
    const area = doc.querySelector<HTMLTextAreaElement>('textarea#code')!
    expect(doc.querySelector('label[for="code"]')!.textContent).toBe('Your codec, my_codec.py')
    const described = area.getAttribute('aria-describedby')!.split(' ').map((id) => doc.getElementById(id)!.textContent!.replace(/\s+/g, ' '))
    expect(described[0]).toContain('subclass Codec, set id to name/version and lossless to True or False, implement encode and decode, and register the class with @register_codec')
    expect(described[1]).toContain('press Esc, then Tab')
  })
  it('lists the modules checked in the worker, names the time limit, and says the code stays on the device', () => {
    const part = doc.getElementById('code-part')!.textContent!.replace(/\s+/g, ' ')
    expect(part).toContain(`${MODULES.join(', ')}.`)
    expect(part).toContain(`longer than ${CODE_SECONDS} s`)
    expect(part).toContain('is not uploaded')
  })
  it('starts with nothing to run: the box is unticked and the editor is empty until the script fills it', () => {
    expect(doc.querySelector<HTMLInputElement>('#code-on')!.hasAttribute('checked')).toBe(false)
    expect(doc.querySelector('textarea#code')!.textContent).toBe('')
  })
  it('shows the lines that use the saved file with the library', () => {
    const code = doc.querySelector('#code-part .code-box pre')!.textContent!
    expect(code).toContain('import my_codec')
    expect(code).toContain('candidates_for(["bytegroup-lzma/1", "zstd/1"])')
  })
})
