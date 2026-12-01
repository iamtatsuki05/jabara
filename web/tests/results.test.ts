import { execFileSync } from 'node:child_process'
import { resolve } from 'node:path'
import { beforeEach, describe, expect, inject, it, vi } from 'vitest'
import { environment } from './fixtures'
import type { BenchReport, BenchRow } from '../src/bench'
import { init, renderReport, show } from '../src/results'
import shipped from '../public/data/bench-synthetic.json'

const text = (id: string) => document.getElementById(id)!.textContent
const hidden = (id: string) => document.getElementById(id)!.hidden
const rows = () => document.querySelectorAll('#roles tbody tr').length

function row(over: Partial<BenchRow> = {}): BenchRow {
  return {
    candidate: 'zstd/1',
    role: 'weight',
    codecs: [{ codec_id: 'zstd/1', params: {}, tensors: 1 }],
    raw_bytes: 1e6,
    stored_bytes: 5e5,
    encode_seconds: 1,
    encode_seconds_all: [1, 2],
    decode_seconds: 1,
    decode_seconds_all: [1, 2],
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

const good = (env: Partial<BenchReport['environment']> = {}) => ({ bench: 1, environment: { ...environment, ...env }, rows: [row()] })

/** Serve `files` by name; a value that is a string is returned as the raw body, anything else as JSON. */
function serve(files: Record<string, unknown>): void {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) => {
      const name = String(url).replace('../data/', '')
      if (!(name in files)) return { ok: false, status: 404 }
      const body = files[name]
      return { ok: true, status: 200, json: async () => (typeof body === 'string' ? JSON.parse(body) : body) }
    }),
  )
}

const entry = (file: string, synthetic = true) => ({ file, title: file, synthetic, note: 'a note' })

beforeEach(() => {
  const body = new DOMParser().parseFromString(inject('pages').results, 'text/html').body
  body.querySelectorAll('script').forEach((s) => s.remove())
  document.body.innerHTML = body.innerHTML
})

describe('results viewer', () => {
  it('clears the previous report, its environment and its banner when the next one fails to load', async () => {
    serve({ 'ok.json': good(), 'bad.json': '{"bench": ', 'blank.json': 'nope' })
    await show(entry('ok.json'))
    expect(rows()).toBeGreaterThan(0)
    expect(hidden('banner')).toBe(false)
    expect(document.querySelectorAll('#env dt').length).toBeGreaterThan(0)

    await show(entry('missing.json'))
    expect(text('error')).toBe('missing.json: HTTP 404')
    expect([rows(), document.querySelectorAll('#env dt').length, hidden('banner'), hidden('environment')]).toEqual([0, 0, true, true])

    await show(entry('ok.json'))
    expect(text('error')).toBe('')
    expect(rows()).toBeGreaterThan(0)

    await show(entry('bad.json'))
    expect(text('error')).toMatch(/^bad\.json: /) // names the file
    expect([rows(), hidden('banner'), hidden('caution')]).toEqual([0, true, true])
  })

  it('lists every report of the manifest and shows the picked one', async () => {
    const manifest = { reports: [entry('a.json'), { ...entry('b.json', false), title: 'Real run' }] }
    serve({ 'manifest.json': manifest, 'a.json': good(), 'b.json': good({ jabara: '9.9.9' }) })
    await init()
    const select = document.getElementById('report') as HTMLSelectElement
    expect([...select.options].map((o) => o.text)).toEqual(['a.json', 'Real run'])
    expect(hidden('picker')).toBe(false)
    expect(hidden('banner')).toBe(false)
    select.value = '1'
    select.onchange!(new Event('change'))
    await vi.waitFor(() => expect(text('env')).toContain('9.9.9'))
    expect(hidden('banner')).toBe(true) // a real report carries no synthetic banner
  })

  it('shows the error and nothing else when the manifest is missing', async () => {
    serve({})
    await init()
    expect(text('error')).toBe('manifest.json: HTTP 404')
    expect([rows(), hidden('environment')]).toEqual([0, true])
  })

  it('does not let a slow earlier load replace a later one', async () => {
    let release!: () => void
    const slow = new Promise<void>((r) => (release = r))
    vi.stubGlobal('fetch', async (url: string) => {
      if (String(url).endsWith('slow.json')) await slow
      return { ok: true, status: 200, json: async () => (String(url).endsWith('slow.json') ? good({ jabara: 'slow' }) : good({ jabara: 'fast' })) }
    })
    const first = show(entry('slow.json'))
    await show(entry('fast.json'))
    release()
    await first
    expect(text('env')).toContain('fast')
    expect(text('env')).not.toContain('slow')
  })

  it('shows a visible caution only when the load average exceeded the CPU count, and explains the environment', async () => {
    serve({ busy: good({ load_average_1m: 22, cpu_count: 10 }), idle: good({ load_average_1m: 2, cpu_count: 10 }) })
    await show(entry('busy'))
    expect(hidden('caution')).toBe(false)
    expect(text('caution-text')).toMatch(/22\.00.*above the CPU count, 10/)
    expect(text('env-note')).toMatch(/load average before the run was 22\.00 on 10 CPUs.*running or waiting to run/)
    await show(entry('idle'))
    expect(hidden('caution')).toBe(true)
    expect(text('env-note')).toMatch(/was 2\.00 on 10 CPUs/)
  })

  it('draws no chart for raw/1, labels it a baseline, and states the unit and the repeats', async () => {
    const raw = row({ candidate: 'raw/1', codecs: [{ codec_id: 'raw/1', params: {}, tensors: 1 }], stored_bytes: 2 ** 20, encode_seconds_all: [0.0001] })
    serve({ r: { ...good(), rows: [raw, row()] } })
    await show(entry('r'))
    const [rawRow, zstdRow] = document.querySelectorAll('#roles tbody tr')
    expect(rawRow.querySelectorAll('td[data-label="Encode"] svg')).toHaveLength(0)
    expect(rawRow.querySelector('td[data-label="Encode"]')!.textContent).toContain('baseline')
    expect(zstdRow.querySelectorAll('td[data-label="Encode"] svg')).toHaveLength(1)
    expect(text('throughput-note')).toMatch(/MB\/s of raw data, where 1 MB is 10\^6 bytes.*KiB and MiB.*best of 5 repeats/)
    expect(document.body.textContent).not.toMatch(/\bpapers?\b/i) // the work is not announced as a paper
  })

  it('lists a role under 1 KiB in a note with its raw size and draws no table for it', async () => {
    serve({ r: { ...good(), rows: [row(), row({ role: 'step', raw_bytes: 8, stored_bytes: 17 })] } })
    await show(entry('r'))
    expect(document.querySelectorAll('#roles h2')).toHaveLength(1)
    expect(text('roles')).toContain('step (8 B)')
  })

  it('says a measured report is measured, with its note, and names the machine and the commit', async () => {
    const commit = '0123456789abcdef0123456789abcdef01234567'
    const measured = { ...entry('m.json', false), note: 'Measured, not synthetic: run r.', commit }
    serve({ 'm.json': good({ cpu_model: 'Test CPU', cpu_count: 32, optional_packages: { zipnn: '0.5.4' } }), 's.json': good() })
    await show(measured)
    expect([hidden('provenance'), hidden('banner')]).toEqual([false, true])
    expect(text('provenance')).toBe('Measured results. Measured, not synthetic: run r.')
    const env = Object.fromEntries([...document.querySelectorAll('#env dt')].map((dt) => [dt.textContent, dt.nextElementSibling!.textContent]))
    expect(env).toMatchObject({
      CPU: 'Test CPU, 32 logical CPUs',
      GPU: 'none: jabara bench codes on the CPU',
      Threads: '1',
      Repeats: '5',
      'Operating system': 'test',
      Python: '3.13',
      zstandard: '0.25',
      zipnn: '0.5.4',
      torch: 'not loaded',
      Commit: commit,
      'Load average, 1 min, before the run': '1.00',
    })

    await show(entry('s.json'))
    expect([hidden('provenance'), hidden('banner')]).toEqual([true, false])
    expect(text('env')).not.toContain('Commit')
  })

  it('groups the picker into measured and synthetic reports in the order of the manifest', async () => {
    const manifest = { reports: [entry('m1.json', false), entry('m2.json', false), entry('s.json')] }
    serve({ 'manifest.json': manifest, 'm1.json': good(), 'm2.json': good(), 's.json': good() })
    await init()
    const groups = [...document.querySelectorAll('#report optgroup')].map((g) => [(g as HTMLOptGroupElement).label, g.children.length])
    expect(groups).toEqual([['Measured results', 2], ['Synthetic data', 1]])
    expect(hidden('provenance')).toBe(false)
  })

  it('renders the shipped report: lossy candidates apart, the 8-byte step role not charted', async () => {
    serve({ s: shipped })
    await show(entry('s'))
    expect([...document.querySelectorAll('#roles h2')].map((h) => h.textContent)).toEqual(['Role: weight', 'Role: adam_m', 'Role: adam_v'])
    expect(text('roles')).toContain('step (8 B)')
    expect(text('error')).toBe('')
  })
})

describe('throughput against jabara bench', () => {
  it('shows for every row the strings that the command line prints for the same report', async () => {
    const root = resolve(import.meta.dirname, '..', '..')
    const lines = JSON.parse(
      execFileSync('uv', ['run', '--no-sync', 'python', 'web/scripts/bench_lines.py', 'web/public/data/bench-synthetic.json'], { cwd: root, encoding: 'utf8' }),
    ) as { candidate: string; role: string; line: string }[]
    serve({ s: shipped })
    await show(entry('s'))
    const cli = (r: { line: string }, word: string) => r.line.match(new RegExp(`${word} (\\S+ MB/s)`))?.[1]
    let compared = 0
    for (const r of shipped.rows.filter((r) => r.raw_bytes >= 64 * 1024)) {
      const want = lines.find((l) => l.candidate === r.candidate && l.role === r.role)!
      const tr = [...document.querySelectorAll('#roles h2')]
        .filter((h) => h.textContent === `Role: ${r.role}`)
        .flatMap((h) => [...h.parentElement!.querySelectorAll('tbody tr')])
        .find((t) => t.querySelector('th .id')!.textContent === r.candidate)!
      for (const [label, word] of [['Encode', 'encode'], ['Decode', 'decode']]) {
        const shown = tr.querySelector(`td[data-label="${label}"] .val`)!.firstChild!.textContent
        expect(shown, `${r.candidate} ${r.role} ${label}`).toBe(cli(want, word))
        compared++
      }
    }
    expect(compared).toBeGreaterThanOrEqual(30)
  })
})

describe('timings in the demo', () => {
  const timing = { resolution: 0.001, shortest: 0.02 }
  const cells = () => [...document.querySelectorAll<HTMLElement>('#roles tbody td')].filter((td) => /Encode|Decode/.test(td.dataset.label ?? ''))

  it('shows neither a time nor a throughput for a best time under the shortest the clock can time', () => {
    const coarse = row({ encode_seconds: 0, encode_seconds_all: [0.001, 0, 0], decode_seconds: 0.05, decode_seconds_all: [0.05, 0.06] })
    renderReport({ bench: 1, environment, rows: [coarse] }, { timing })
    const [encode, decode] = cells()
    expect(encode.querySelector('.val')!.textContent).toBe('below timer resolution')
    expect(decode.textContent).toContain('20 MB/s')
    expect(decode.textContent).toContain('best 50 ms')
  })

  it('shows tenths of a millisecond only when the clock resolves them', () => {
    const timed = row({ encode_seconds: 0.0123, encode_seconds_all: [0.0123], decode_seconds: 0.0123, decode_seconds_all: [0.0123] })
    renderReport({ bench: 1, environment, rows: [timed] }, { timing: { resolution: 0.0001, shortest: 0.002 } })
    expect(cells()[0].textContent).toContain('best 12.3 ms')
  })
})
