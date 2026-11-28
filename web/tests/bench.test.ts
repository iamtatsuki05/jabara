import { describe, expect, it } from 'vitest'
import {
  codecSummary,
  decodeSpeed,
  encodeSpeed,
  groupByRole,
  parseBench,
  parseManifest,
  ratio,
  spread,
  throughput,
  type BenchReport,
  type BenchRow,
} from '../src/bench'

import manifest from '../public/data/manifest.json'
import shipped from '../public/data/bench-synthetic.json'

function row(over: Partial<BenchRow> = {}): BenchRow {
  return {
    candidate: 'zstd/1',
    role: 'weight',
    codecs: [{ codec_id: 'zstd/1', params: { level: 3 }, tensors: 2 }],
    raw_bytes: 4 * 2 ** 20,
    stored_bytes: 2 ** 21,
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

const report = (rows: BenchRow[]): BenchReport => ({ bench: 1, environment: {} as BenchReport['environment'], rows })

describe('shipped data', () => {
  it('parses the manifest and the synthetic report it lists', () => {
    const entries = parseManifest(manifest)
    expect(entries[0].synthetic).toBe(true)
    expect(parseBench(shipped).rows.length).toBeGreaterThan(0)
  })
})

describe('ratio and throughput', () => {
  it('computes stored/raw and null for a zero-byte role', () => {
    expect(ratio(row())).toBe(0.5)
    expect(ratio(row({ raw_bytes: 0, stored_bytes: 0 }))).toBeNull()
  })

  it('computes MiB per second and guards a non-positive time', () => {
    expect(throughput(2 ** 21, 2)).toBe(1)
    expect(throughput(100, 0)).toBeNull()
  })

  it('spreads the rate over every repeat, not only the fastest', () => {
    expect(spread(4 * 2 ** 20, [2, 1, 4])).toEqual({ best: 4, slowest: 1, runs: 3 })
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

describe('grouping', () => {
  it('splits each role into lossless and lossy rows by the row flag', () => {
    const lossy = row({ candidate: 'quant8-log/1', lossless: false, check_decode: true, bit_exact: false, max_abs_err: 0.1 })
    const groups = groupByRole(report([row(), lossy, row({ role: 'adam_m' })]))
    expect(groups.map((g) => g.role)).toEqual(['weight', 'adam_m'])
    expect(groups[0].lossless.map((r) => r.candidate)).toEqual(['zstd/1'])
    expect(groups[0].lossy.map((r) => r.candidate)).toEqual(['quant8-log/1'])
    expect(groups[1].lossy).toEqual([])
  })

  it('keeps every lossless row of the shipped report bit-exact and separates its lossy rows', () => {
    const groups = groupByRole(parseBench(shipped))
    for (const g of groups) {
      expect(g.lossless.every((r) => r.lossless && r.bit_exact)).toBe(true)
      expect(g.lossy.every((r) => !r.lossless && r.check_decode)).toBe(true)
    }
    expect(groups.some((g) => g.lossy.length > 0)).toBe(true)
  })

  it('names the codecs that coded a row', () => {
    expect(codecSummary(row())).toBe('zstd/1 × 2')
  })
})

describe('validation', () => {
  it('rejects other JSON and malformed rows', () => {
    expect(() => parseBench({ bench: 2 })).toThrow(/not a bench report/)
    expect(() => parseBench({ bench: 1, environment: {}, rows: [{ candidate: 'x' }] })).toThrow(/rows\[0\]/)
  })

  it('rejects a row that has a decode time and a decode error', () => {
    const bad = { ...row(), decode_error: 'x' }
    expect(() => parseBench({ bench: 1, environment: {}, rows: [bad] })).toThrow(/decode_error/)
  })

  it('rejects an empty or malformed manifest', () => {
    expect(() => parseManifest({ reports: [] })).toThrow(/manifest/)
    expect(() => parseManifest({ reports: [{ file: 'a.json' }] })).toThrow(/reports\[0\]/)
  })
})
