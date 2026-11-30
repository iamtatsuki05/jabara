import { describe, expect, inject, it } from 'vitest'
import type { BenchReport, BenchRow } from '../src/bench'
import { CODEC_INFO, ROLE_INFO } from '../src/demo/codecs'
import { OPTIMIZER_ROLES, CODECS } from '../src/demo/registry.generated'
import { bars, summarize } from '../src/demo/summary'
import { apply, chart } from '../src/demo/view'
import { environment } from './fixtures'

function row(over: Partial<BenchRow>): BenchRow {
  return {
    candidate: 'zstd/1',
    role: 'weight',
    codecs: [{ codec_id: over.candidate ?? 'zstd/1', params: {}, tensors: 1 }],
    raw_bytes: 1000,
    stored_bytes: 800,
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
    ...over,
  }
}

const report = (rows: BenchRow[]): BenchReport => ({ bench: 1, environment, rows })

describe('the registries the page names things from', () => {
  it('has a label for every built-in codec and an entry for every role a tensor can take', () => {
    expect(Object.keys(CODEC_INFO).sort()).toEqual(CODECS.map((c) => c.id).sort())
    expect(Object.keys(ROLE_INFO).sort()).toEqual(['weight', ...Object.values(OPTIMIZER_ROLES)].sort())
  })

  it('says the same about each role in the static page as in the result', () => {
    const doc = new DOMParser().parseFromString(inject('pages').demo, 'text/html')
    const items = [...doc.querySelectorAll<HTMLElement>('#role-list > div')]
    expect(items.length).toBe(4)
    for (const item of items) {
      const info = ROLE_INFO[item.dataset.role!]
      expect(item.querySelector('dt')!.textContent).toBe(info.label)
      expect(item.querySelector('dd')!.textContent).toBe(info.blurb)
      expect(item.querySelector('.swatch')!.classList.contains(`role-${info.slot}`)).toBe(true)
    }
  })
})

describe('summary of a report', () => {
  const rows = [
    row({ candidate: 'zstd/1', role: 'step', raw_bytes: 8, stored_bytes: 20 }),
    row({ candidate: 'zstd/1', role: 'adam_v', raw_bytes: 1000, stored_bytes: 700 }),
    row({ candidate: 'zstd/1', role: 'weight', raw_bytes: 2000, stored_bytes: 1900 }),
    row({ candidate: 'quant8-linear/1', role: 'weight', raw_bytes: 2000, stored_bytes: 500, lossless: false, bit_exact: false, max_abs_err: 0.01 }),
    row({ candidate: 'quant8-linear/1', role: 'adam_v', raw_bytes: 1000, stored_bytes: 250, lossless: false, bit_exact: false, max_abs_err: 0.5 }),
    // The step counters are integers: the quantizer stores them losslessly, and the candidate stays lossy.
    row({ candidate: 'quant8-linear/1', role: 'step', raw_bytes: 8, stored_bytes: 30 }),
    row({ candidate: 'sub-delta/1', role: 'weight', raw_bytes: 2000, stored_bytes: 1200, needs_base: true }),
    row({ candidate: 'sub-delta/1', role: 'adam_v', raw_bytes: 1000, stored_bytes: 600, needs_base: true }),
    row({ candidate: 'sub-delta/1', role: 'step', raw_bytes: 8, stored_bytes: 30, needs_base: true }),
  ]
  const s = summarize(report(rows))

  it('lists the parts in the order of the roles, whatever order the report has', () => {
    expect(s.roles).toEqual([
      { role: 'weight', raw: 2000 },
      { role: 'adam_v', raw: 1000 },
      { role: 'step', raw: 8 },
    ])
    expect(s.raw).toBe(3008)
  })

  it('totals the stored bytes of every role of a codec and lists lossless, then delta, then lossy', () => {
    expect(s.codecs.map((c) => [c.candidate, c.group, c.stored])).toEqual([
      ['zstd/1', 'lossless', 2620],
      ['sub-delta/1', 'delta', 1830],
      ['quant8-linear/1', 'lossy', 780],
    ])
  })

  it('proves a lossless codec bit-exact only when every role is, and names the largest error of a lossy one', () => {
    expect(s.codecs[0].verdict).toEqual({ kind: 'exact' })
    expect(s.codecs[2].verdict).toEqual({ kind: 'changed', maxAbsErr: 0.5, role: 'adam_v' })
    const broken = summarize(report([row({ role: 'weight' }), row({ role: 'adam_m', bit_exact: false })]))
    expect(broken.codecs[0].verdict).toEqual({ kind: 'mismatch', roles: ['adam_m'] })
    const failed = summarize(report([row({ role: 'weight' }), row({ role: 'adam_m', decode_error: "m chunk 0: checksum mismatch", decode_seconds: null, decode_seconds_all: null, bit_exact: false })]))
    expect(failed.codecs[0].verdict).toEqual({ kind: 'failed', error: 'm chunk 0: checksum mismatch', role: 'adam_m' })
  })

  it('scales a role view to the raw bytes of the role, or further when a codec stored more than that', () => {
    expect(bars(s, 'weight')).toMatchObject({ raw: 2000, scale: 2000 })
    expect(bars(s, 'step')).toMatchObject({ raw: 8, scale: 30 })
    expect(bars(s, null).bars.map((b) => b.stored)).toEqual([2620, 1830, 780])
  })
})

describe('the chart', () => {
  const s = summarize(
    report([
      row({ candidate: 'raw/1', role: 'weight', raw_bytes: 3000, stored_bytes: 3000 }),
      row({ candidate: 'raw/1', role: 'adam_m', raw_bytes: 1000, stored_bytes: 1000 }),
      row({ candidate: 'zstd/1', role: 'weight', raw_bytes: 3000, stored_bytes: 1500 }),
      row({ candidate: 'zstd/1', role: 'adam_m', raw_bytes: 1000, stored_bytes: 500 }),
      row({ candidate: 'quant8-log/1', role: 'weight', raw_bytes: 3000, stored_bytes: 750, lossless: false, bit_exact: false, max_abs_err: 0.0123 }),
      row({ candidate: 'quant8-log/1', role: 'adam_m', raw_bytes: 1000, stored_bytes: 250, lossless: false, bit_exact: false, max_abs_err: 0.001 }),
    ]),
  )
  const render = () => {
    document.body.innerHTML = ''
    const root = chart(
      s.codecs.map((c) => ({ candidate: c.candidate, group: c.group, result: c })),
      s.roles.map((r) => r.role),
      null,
    )
    document.body.append(root)
    return root
  }
  const widths = (root: HTMLElement, id: string) => [...root.querySelectorAll<HTMLElement>(`li[data-candidate="${id}"] .seg`)].map((e) => e.style.width)
  const text = (root: HTMLElement, id: string, sel: string) => root.querySelector(`li[data-candidate="${id}"] ${sel}`)!.textContent

  it('draws each part as wide as its stored bytes against the raw checkpoint, with the share and the size beside it', () => {
    const root = render()
    apply(root, s, null)
    expect(widths(root, 'raw/1')).toEqual(['75%', '25%'])
    expect(widths(root, 'zstd/1')).toEqual(['37.5%', '12.5%'])
    expect(text(root, 'zstd/1', '.bar-value strong')).toBe('50.0%')
    expect(text(root, 'zstd/1', '.bar-value small')).toBe('1.95 KiB')
  })

  it('shows the round trip as the proof, and marks the lossy codec with its error', () => {
    const root = render()
    expect(text(root, 'zstd/1', '.chip')).toBe('Bit-exact')
    expect(root.querySelector('li[data-candidate="quant8-log/1"]')!.classList.contains('lossy')).toBe(true)
    expect(text(root, 'quant8-log/1', '.chip')).toBe('Values changedmax error 1.23e-2 (weights)')
    expect(root.querySelector('code, .id')).toBeNull() // the ids stay out of the chart; each name carries its id as a title
    expect(root.querySelector<HTMLElement>('li[data-candidate="zstd/1"] .bar-name')!.title).toBe('zstd/1')
  })

  it('moves to one role by resizing the same bars, scaled to that role', () => {
    const root = render()
    apply(root, s, null)
    const before = root.querySelector('li[data-candidate="zstd/1"] .seg')
    apply(root, s, 'adam_m')
    expect(root.querySelector('li[data-candidate="zstd/1"] .seg')).toBe(before)
    expect(widths(root, 'zstd/1')).toEqual(['0%', '50%'])
    expect(text(root, 'quant8-log/1', '.bar-value strong')).toBe('25.0%')
  })
})

describe('the page opened from a file', () => {
  /** The page as a browser at `url` builds it: its inline script runs, then the document finishes loading. */
  const open = (url: string) => {
    const doc = new DOMParser().parseFromString(inject('pages').demo, 'text/html')
    const script = [...doc.querySelectorAll('script:not([src]):not([type="application/ld+json"])')].map((s) => s.textContent).join('\n')
    new Function('location', 'document', script)(new URL(url), doc)
    doc.dispatchEvent(new Event('DOMContentLoaded'))
    return doc
  }

  it('says why the demo cannot run, says how to open it, and points the links at the published site', () => {
    const doc = open('file:///home/someone/jabara/web/demo/index.html')
    expect(doc.getElementById('from-file')!.hidden).toBe(false)
    expect(doc.getElementById('from-file')!.textContent).toContain('opened from a file')
    expect(doc.querySelector('main')!.hidden).toBe(true)
    const hrefs = Object.fromEntries([...doc.querySelectorAll<HTMLAnchorElement>('header a')].map((a) => [a.textContent, a.href]))
    expect(hrefs).toMatchObject({
      Jabara: 'https://iamtatsuki05.github.io/jabara/',
      Docs: 'https://iamtatsuki05.github.io/jabara/docs/',
      Results: 'https://iamtatsuki05.github.io/jabara/results/',
    })
  })

  it('stays out of the way when the page is served', () => {
    const doc = open('https://iamtatsuki05.github.io/jabara/demo/')
    expect(doc.getElementById('from-file')!.hidden).toBe(true)
    expect(doc.querySelector('main')!.hidden).toBe(false)
    expect(doc.querySelector<HTMLAnchorElement>('nav a[href="../docs/"]')).not.toBeNull()
  })
})
