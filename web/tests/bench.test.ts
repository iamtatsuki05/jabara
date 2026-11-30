import { describe, expect, it } from 'vitest'
import {
  chartScale,
  codecSummary,
  decodeSpeed,
  encodeSpeed,
  fmtRate,
  groupByRole,
  isIdentity,
  isLosslessFallback,
  lossyCandidates,
  overloaded,
  parseBench,
  parseManifest,
  problems,
  ratio,
  splitTiny,
  spread,
  throughput,
  type BenchReport,
  type BenchRow,
} from '../src/bench'

import { environment } from './fixtures'
import manifest from '../public/data/manifest.json'
import shipped from '../public/data/bench-synthetic.json'

function row(over: Partial<BenchRow> = {}): BenchRow {
  return {
    candidate: 'zstd/1',
    role: 'weight',
    codecs: [{ codec_id: 'zstd/1', params: { level: 3 }, tensors: 2 }],
    raw_bytes: 4e6,
    stored_bytes: 2e6,
    encode_seconds: 1,
    encode_seconds_all: [2, 1, 4],
    decode_seconds: 0.5,
    decode_seconds_all: [0.5, 1],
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

describe('shipped data', () => {
  it('parses the manifest: the measured reports first, each with its commit, then the synthetic report', () => {
    const entries = parseManifest(manifest)
    const measured = entries.filter((e) => !e.synthetic)
    expect(measured.length).toBeGreaterThan(0)
    expect(entries.slice(0, measured.length)).toEqual(measured)
    expect(measured.every((e) => /^[0-9a-f]{40}$/.test(e.commit ?? ''))).toBe(true)
    expect(entries.at(-1)).toMatchObject({ file: 'bench-synthetic.json', synthetic: true })
    expect(entries.at(-1)!.commit).toBeUndefined()
    expect(parseBench(shipped).rows.length).toBeGreaterThan(0)
  })
})

describe('ratio and throughput', () => {
  it('computes stored/raw and null for a zero-byte role', () => {
    expect(ratio(row())).toBe(0.5)
    expect(ratio(row({ raw_bytes: 0, stored_bytes: 0 }))).toBeNull()
  })

  it('computes MB per second, MB being 10^6 bytes, and guards a non-positive time', () => {
    expect(throughput(2e6, 2)).toBe(1)
    expect(throughput(2 ** 20, 1)).toBeCloseTo(1.048576, 12)
    expect(throughput(100, 0)).toBeNull()
  })

  it('formats a rate as jabara bench does: whole from 10, two significant digits below, ties to even', () => {
    const cases: [number, string][] = [
      [38015.4, '38015'], [10, '10'], [12.5, '12'], [13.5, '14'], [9.96, '10'], [9.94, '9.9'], [1.25, '1.2'], [1.35, '1.4'],
      [0.16, '0.16'], [0.125, '0.12'], [5, '5'], [2.5, '2.5'], [0.00012, '0.00012'], [0.00001, '1e-05'], [0.000012, '1.2e-05'],
    ]
    for (const [v, want] of cases) expect(fmtRate(v), String(v)).toBe(want)
  })

  it('spreads the rate over every repeat, not only the fastest', () => {
    expect(spread(4e6, [2, 1, 4])).toEqual({ best: 4, slowest: 1, runs: 3 })
    expect(spread(100, [0, 0])).toBeNull()
  })
})

describe('speed of a row', () => {
  it('reads encode and decode rates from every repeat', () => {
    expect(encodeSpeed(row())).toEqual({ kind: 'rate', spread: { best: 4, slowest: 1, runs: 3 } })
    expect(decodeSpeed(row())).toEqual({ kind: 'rate', spread: { best: 8, slowest: 4, runs: 2 } })
  })

  it('shows a failed decode as failed with its message, never as a number', () => {
    const failed = row({ decode_seconds: null, decode_seconds_all: null, decode_error: 'crc mismatch', bit_exact: false, max_abs_err: null })
    expect(decodeSpeed(failed)).toEqual({ kind: 'failed', error: 'crc mismatch' })
    expect(encodeSpeed(failed).kind).toBe('rate')
  })

  it('does not time a role too small to time', () => {
    const tiny = row({ raw_bytes: 8, stored_bytes: 17 })
    expect(encodeSpeed(tiny).kind).toBe('untimed')
    expect(decodeSpeed(tiny).kind).toBe('untimed')
  })
})

const lossyRow = (over: Partial<BenchRow> = {}) =>
  row({ candidate: 'quant8-log/1', codecs: [{ codec_id: 'quant8-log/1', params: {}, tensors: 1 }], lossless: false, check_decode: true, bit_exact: false, max_abs_err: 0.1, ...over })

describe('grouping', () => {
  it('groups by candidate: every row of a lossy candidate is lossy, and a lossless fallback row is marked', () => {
    const fallback = lossyRow({ role: 'adam_m', lossless: true, bit_exact: true, max_abs_err: 0, fallback_tensors: 1 })
    const rows = [row(), lossyRow(), row({ role: 'adam_m' }), fallback]
    const groups = groupByRole(report(rows))
    expect(groups.map((g) => g.role)).toEqual(['weight', 'adam_m'])
    expect(groups[0].lossless.map((r) => r.candidate)).toEqual(['zstd/1'])
    expect(groups[0].lossy.map((r) => r.candidate)).toEqual(['quant8-log/1'])
    expect(groups[1].lossless.map((r) => r.candidate)).toEqual(['zstd/1'])
    expect(groups[1].lossy).toEqual([fallback]) // not in the lossless table, though its own flag is lossless
    const lossy = lossyCandidates(report(rows))
    expect(isLosslessFallback(fallback, lossy)).toBe(true)
    expect(isLosslessFallback(lossyRow(), lossy)).toBe(false)
    expect(isLosslessFallback(row(), lossy)).toBe(false)
  })

  it('keeps every row of a lossless candidate bit-exact and puts lossy candidates apart in the shipped report', () => {
    const data = parseBench(shipped)
    const lossy = lossyCandidates(data)
    expect([...lossy].sort()).toEqual(['quant8-linear/1', 'quant8-log/1'])
    for (const g of groupByRole(data)) {
      expect(g.lossless.every((r) => r.lossless && r.bit_exact && !lossy.has(r.candidate))).toBe(true)
      expect(g.lossy.every((r) => lossy.has(r.candidate))).toBe(true)
    }
  })

  it('names the codecs that coded a row', () => {
    expect(codecSummary(row())).toBe('zstd/1 × 2')
  })
})

describe('tiny roles', () => {
  const step = (over: Partial<BenchRow> = {}) => row({ role: 'step', raw_bytes: 8, stored_bytes: 17, ...over })

  it('does not chart a role under 1 KiB and lists it with its raw size', () => {
    const { charted, tiny } = splitTiny(groupByRole(report([row(), step(), step({ candidate: 'raw/1' })])))
    expect(charted.map((g) => g.role)).toEqual(['weight'])
    expect(tiny.map((g) => [g.role, g.rawBytes])).toEqual([['step', 8]])
    expect(splitTiny(groupByRole(report([row({ raw_bytes: 1024 })]))).charted).toHaveLength(1)
  })

  it('still reports a failure in a tiny role', () => {
    const bad = step({ decode_seconds: null, decode_seconds_all: null, decode_error: 'crc', bit_exact: false })
    expect(problems(groupByRole(report([bad]))[0])).toEqual(['zstd/1: decode failed (crc)'])
    expect(problems(groupByRole(report([step({ bit_exact: false })]))[0])).toEqual(['zstd/1: not bit-exact though lossless'])
    expect(problems(groupByRole(report([step()]))[0])).toEqual([])
  })
})

describe('chart scale', () => {
  const raw = row({ candidate: 'raw/1', codecs: [{ codec_id: 'raw/1', params: {}, tensors: 1 }], encode_seconds_all: [0.0001] })

  it('leaves the identity baseline out of the scale', () => {
    expect(isIdentity(raw)).toBe(true)
    expect(isIdentity(row())).toBe(false)
    expect(encodeSpeed(raw).kind).toBe('rate')
    expect(chartScale([raw, row()], encodeSpeed)).toBe(4) // zstd/1 best, not raw/1 at 40000 MB/s
  })

  it('is at least 1, also when only the baseline is present', () => {
    expect(chartScale([raw], encodeSpeed)).toBe(1)
  })
})

describe('load of the machine', () => {
  it('is overloaded only when the 1-minute load average exceeds the CPU count', () => {
    expect(overloaded({ ...environment, load_average_1m: 22, cpu_count: 10 })).toBe(true)
    expect(overloaded({ ...environment, load_average_1m: 10, cpu_count: 10 })).toBe(false)
    expect(overloaded({ ...environment, load_average_1m: null })).toBe(false)
    expect(overloaded({ ...environment, cpu_count: null })).toBe(false)
  })

  it('ships a report with at least 5 repeats', () => {
    expect(parseBench(shipped).environment.repeats).toBeGreaterThanOrEqual(5)
  })
})

describe('validation', () => {
  it('rejects other JSON and malformed rows', () => {
    expect(() => parseBench({ bench: 2 })).toThrow(/not a bench report/)
    expect(() => parseBench({ bench: 1, environment, rows: [{ candidate: 'x' }] })).toThrow(/rows\[0\]/)
  })

  it('rejects a report whose environment is empty or malformed', () => {
    expect(() => parseBench({ bench: 1, environment: {}, rows: [row()] })).toThrow(/environment\.jabara/)
    expect(() => parseBench({ bench: 1, environment: { ...environment, repeats: '5' }, rows: [row()] })).toThrow(/environment\.repeats/)
    expect(parseBench({ bench: 1, environment, rows: [row()] }).rows).toHaveLength(1)
  })

  it('rejects a row that has a decode time and a decode error', () => {
    const bad = { ...row(), decode_error: 'x' }
    expect(() => parseBench({ bench: 1, environment, rows: [bad] })).toThrow(/decode_error/)
  })

  it('rejects an empty or malformed manifest', () => {
    expect(() => parseManifest({ reports: [] })).toThrow(/manifest/)
    expect(() => parseManifest({ reports: [{ file: 'a.json' }] })).toThrow(/reports\[0\]/)
    const entry = { file: 'a.json', title: 'a', synthetic: false, note: '' }
    expect(() => parseManifest({ reports: [{ ...entry, commit: 'main' }] })).toThrow(/reports\[0\]\.commit/)
    expect(parseManifest({ reports: [{ ...entry, commit: 'a'.repeat(40) }] })[0].commit).toBe('a'.repeat(40))
  })
})
