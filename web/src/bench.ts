import type { BenchReport, BenchRow } from './report.generated'

export type { BenchReport, BenchRow }

export const MIB = 2 ** 20
/** Below this many raw bytes a run is too short to time: the throughput would measure the clock. */
export const MIN_TIMED_BYTES = 64 * 1024

export interface ManifestEntry {
  file: string
  title: string
  synthetic: boolean
  note: string
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

/** Check the manifest that lists the report files. Throws an Error that names the problem. */
export function parseManifest(json: unknown): ManifestEntry[] {
  if (!isRecord(json) || !Array.isArray(json.reports) || json.reports.length === 0) {
    throw new Error('manifest: expected {"reports": [...]} with at least one report')
  }
  return json.reports.map((e: unknown, i: number) => {
    if (
      !isRecord(e) ||
      typeof e.file !== 'string' ||
      typeof e.title !== 'string' ||
      typeof e.synthetic !== 'boolean' ||
      typeof e.note !== 'string'
    ) {
      throw new Error(`manifest: reports[${i}] needs string file, title, note and boolean synthetic`)
    }
    return { file: e.file, title: e.title, synthetic: e.synthetic, note: e.note }
  })
}

const NUMBERS = ['raw_bytes', 'stored_bytes', 'encode_seconds', 'fallback_tensors'] as const
const BOOLEANS = ['lossless', 'needs_base', 'check_decode', 'bit_exact'] as const
const nullable = (v: unknown, type: string) => v === null || typeof v === type
const numberList = (v: unknown) => Array.isArray(v) && v.length > 0 && v.every((x) => typeof x === 'number')

function rowProblem(row: unknown): string | null {
  if (!isRecord(row)) return 'is not an object'
  if (typeof row.candidate !== 'string' || typeof row.role !== 'string') return 'needs candidate and role'
  for (const k of NUMBERS) if (typeof row[k] !== 'number') return `needs a number ${k}`
  for (const k of BOOLEANS) if (typeof row[k] !== 'boolean') return `needs a boolean ${k}`
  if (!Array.isArray(row.codecs)) return 'needs a codecs list'
  if (!numberList(row.encode_seconds_all)) return 'needs a non-empty encode_seconds_all'
  if (!nullable(row.max_abs_err, 'number')) return 'needs max_abs_err as a number or null'
  if (!nullable(row.decode_seconds, 'number') || !nullable(row.decode_error, 'string')) {
    return 'needs decode_seconds and decode_error as number or string, or null'
  }
  if (row.decode_seconds_all !== null && !numberList(row.decode_seconds_all)) return 'has a bad decode_seconds_all'
  const failed = row.decode_error !== null
  if (failed !== (row.decode_seconds === null) || failed !== (row.decode_seconds_all === null)) {
    return 'has decode times exactly when it has no decode_error'
  }
  return null
}

/** Check that parsed JSON has the shape of a BenchReport. Throws an Error that names the problem. */
export function parseBench(json: unknown): BenchReport {
  if (!isRecord(json) || json.bench !== 1 || !isRecord(json.environment) || !Array.isArray(json.rows)) {
    throw new Error('not a bench report: expected {"bench": 1, "environment": {...}, "rows": [...]}')
  }
  json.rows.forEach((row, i) => {
    const problem = rowProblem(row)
    if (problem) throw new Error(`bench report: rows[${i}] ${problem}`)
  })
  return json as unknown as BenchReport
}

/** Stored over raw, as a fraction; smaller is better. A zero-byte role has no ratio. */
export function ratio(row: BenchRow): number | null {
  return row.raw_bytes > 0 ? row.stored_bytes / row.raw_bytes : null
}

/** Raw MiB per second. Null when the time is not positive. */
export function throughput(rawBytes: number, seconds: number): number | null {
  return seconds > 0 ? rawBytes / MIB / seconds : null
}

/** Throughput over the repeats of one row: `best` is from the fastest run, `slowest` from the slowest. */
export interface Spread {
  best: number
  slowest: number
  runs: number
}

export function spread(rawBytes: number, seconds: number[]): Spread | null {
  const rates = seconds.map((s) => throughput(rawBytes, s)).filter((r): r is number => r !== null)
  if (rates.length === 0) return null
  return { best: Math.max(...rates), slowest: Math.min(...rates), runs: seconds.length }
}

export type Speed =
  | { kind: 'rate'; spread: Spread }
  | { kind: 'failed'; error: string }
  | { kind: 'untimed' }

/** Encode speed. A role under MIN_TIMED_BYTES is untimed. */
export function encodeSpeed(row: BenchRow): Speed {
  if (row.raw_bytes < MIN_TIMED_BYTES) return { kind: 'untimed' }
  const s = spread(row.raw_bytes, row.encode_seconds_all)
  return s ? { kind: 'rate', spread: s } : { kind: 'untimed' }
}

/** Decode speed. A row whose decode failed is `failed`, never a number. */
export function decodeSpeed(row: BenchRow): Speed {
  if (row.decode_error !== null || row.decode_seconds_all === null) {
    return { kind: 'failed', error: row.decode_error ?? 'decode failed' }
  }
  if (row.raw_bytes < MIN_TIMED_BYTES) return { kind: 'untimed' }
  const s = spread(row.raw_bytes, row.decode_seconds_all)
  return s ? { kind: 'rate', spread: s } : { kind: 'untimed' }
}

export interface RoleGroups {
  role: string
  lossless: BenchRow[]
  lossy: BenchRow[]
}

/** Rows of each role in first-seen order, split by the row's own `lossless` flag. */
export function groupByRole(report: BenchReport): RoleGroups[] {
  const roles = [...new Set(report.rows.map((r) => r.role))]
  return roles.map((role) => {
    const rows = report.rows.filter((r) => r.role === role)
    return { role, lossless: rows.filter((r) => r.lossless), lossy: rows.filter((r) => !r.lossless) }
  })
}

/** The codecs of a row as "id x tensors", in the order the report lists them. */
export function codecSummary(row: BenchRow): string {
  return row.codecs.map((c) => `${c.codec_id} × ${c.tensors}`).join(', ')
}
