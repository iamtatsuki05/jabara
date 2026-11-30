import type { BenchReport, BenchRow } from './report.generated'

export type { BenchReport, BenchRow }

/** The unit of a rate, as in the paper and `jabara bench`: 1 MB is 10^6 bytes. */
export const MB = 1e6
/** Below this many raw bytes a run is too short to time: the throughput would measure the clock. */
export const MIN_TIMED_BYTES = 64 * 1024
/** A role with fewer raw bytes is not charted: a percentage of 8 bytes says nothing about a codec. */
export const MIN_CHARTED_BYTES = 1024

export interface ManifestEntry {
  file: string
  title: string
  synthetic: boolean
  note: string
  /** The git commit of the code that measured a measured report; absent for synthetic data. */
  commit?: string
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
    if (e.commit !== undefined && !(typeof e.commit === 'string' && /^[0-9a-f]{40}$/.test(e.commit))) {
      throw new Error(`manifest: reports[${i}].commit must be a 40-digit git commit`)
    }
    const entry: ManifestEntry = { file: e.file, title: e.title, synthetic: e.synthetic, note: e.note }
    return e.commit === undefined ? entry : { ...entry, commit: e.commit }
  })
}

const NUMBERS = ['raw_bytes', 'stored_bytes', 'encode_seconds', 'fallback_tensors'] as const
const BOOLEANS = ['lossless', 'needs_base', 'check_decode', 'bit_exact'] as const
const nullable = (v: unknown, type: string) => v === null || typeof v === type
const numberList = (v: unknown) => Array.isArray(v) && v.length > 0 && v.every((x) => typeof x === 'number')

const ENV_STRINGS = ['jabara', 'python', 'platform', 'machine', 'numpy', 'zstandard'] as const
const ENV_NUMBERS = ['threads', 'repeats', 'warmup_passes', 'spin_seconds', 'chunk_size'] as const
const ENV_NULLABLE = ['cpu_model', 'cpu_count', 'load_average_1m'] as const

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
  const env = json.environment
  const wrong =
    ENV_STRINGS.find((k) => typeof env[k] !== 'string') ??
    ENV_NUMBERS.find((k) => typeof env[k] !== 'number') ??
    ENV_NULLABLE.find((k) => !nullable(env[k], k === 'cpu_model' ? 'string' : 'number')) ??
    (isRecord(env.optional_packages) ? undefined : 'optional_packages')
  if (wrong) throw new Error(`bench report: environment.${wrong} is missing or has the wrong type`)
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

/** Raw MB per second, MB being 10^6 bytes. Null when the time is not positive. */
export function throughput(rawBytes: number, seconds: number): number | null {
  return seconds > 0 ? rawBytes / seconds / MB : null
}

/** `format(v, '.0f')` of Python: a tie goes to the even integer, where `toFixed` rounds it up. */
function wholeNumber(v: number): string {
  return v % 1 === 0.5 && Math.floor(v) % 2 === 0 ? String(Math.floor(v)) : v.toFixed(0)
}

/** `format(v, '.2g')` of Python, for 0 < v < 10: two significant digits, trailing zeros dropped, exponent form below 1e-4. */
function twoSignificant(v: number): string {
  const [m, e] = v.toExponential(99).split('e')
  const digits = m.replace('.', '')
  const tieDown = digits[2] === '5' && /^0*$/.test(digits.slice(3)) && Number(digits[1]) % 2 === 0
  const [mantissa, exp] = (tieDown ? `${digits[0]}.${digits[1]}e${e}` : v.toExponential(1)).split('e')
  const exponent = Number(exp)
  if (exponent < -4) return `${mantissa.replace(/\.?0+$/, '')}e-${String(-exponent).padStart(2, '0')}`
  return String(Number(`${mantissa}e${exponent}`))
}

/** A rate in MB/s, number only, by the rule of `jabara bench`: whole numbers from 10 up, two significant digits below. */
export function fmtRate(mbPerS: number): string {
  return mbPerS >= 10 ? wholeNumber(mbPerS) : twoSignificant(mbPerS)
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
  /** The best time is too few ticks of the clock to give a time or a throughput. */
  | { kind: 'coarse' }

/** `speed`, or `coarse` when the best time `best` is under `shortest` seconds. A failed decode stays failed. */
export function coarsen(speed: Speed, best: number | null, shortest: number): Speed {
  return speed.kind !== 'failed' && best !== null && best < shortest ? { kind: 'coarse' } : speed
}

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
  /** Raw bytes of the role, from its first row; every candidate codes the same tensors. */
  rawBytes: number
  lossless: BenchRow[]
  lossy: BenchRow[]
}

/** A candidate is lossy if any of its rows, in any role, is lossy. */
export function lossyCandidates(report: BenchReport): Set<string> {
  return new Set(report.rows.filter((r) => !r.lossless).map((r) => r.candidate))
}

/** A row of a lossy candidate that was coded losslessly: the fallback for a tensor the lossy codec cannot take. */
export function isLosslessFallback(row: BenchRow, lossy: Set<string>): boolean {
  return row.lossless && lossy.has(row.candidate)
}

/** The identity baseline: every codec of the row is `raw/1`. Its throughput is a memory copy. */
export function isIdentity(row: BenchRow): boolean {
  return row.codecs.length > 0 && row.codecs.every((c) => c.codec_id === 'raw/1')
}

/** Rows of each role in first-seen order, split by candidate: all rows of a lossy candidate go to `lossy`. */
export function groupByRole(report: BenchReport): RoleGroups[] {
  const lossy = lossyCandidates(report)
  const roles = [...new Set(report.rows.map((r) => r.role))]
  return roles.map((role) => {
    const rows = report.rows.filter((r) => r.role === role)
    return {
      role,
      rawBytes: rows[0].raw_bytes,
      lossless: rows.filter((r) => !lossy.has(r.candidate)),
      lossy: rows.filter((r) => lossy.has(r.candidate)),
    }
  })
}

/** Roles to chart, and roles too small to chart. */
export function splitTiny(groups: RoleGroups[]): { charted: RoleGroups[]; tiny: RoleGroups[] } {
  return {
    charted: groups.filter((g) => g.rawBytes >= MIN_CHARTED_BYTES),
    tiny: groups.filter((g) => g.rawBytes < MIN_CHARTED_BYTES),
  }
}

/** Rows of a role that went wrong, so that leaving the role out of the charts cannot hide a failure. */
export function problems(group: RoleGroups): string[] {
  return [...group.lossless, ...group.lossy].flatMap((r) => {
    if (r.decode_error !== null) return [`${r.candidate}: decode failed (${r.decode_error})`]
    if (r.lossless && !r.bit_exact) return [`${r.candidate}: not bit-exact though lossless`]
    return []
  })
}

/** The best throughput of the rows a chart is scaled to: the identity baseline is left out. Never below 1. */
export function chartScale(rows: BenchRow[], pick: (r: BenchRow) => Speed): number {
  return Math.max(
    1,
    ...rows.map((r) => {
      const speed = pick(r)
      return isIdentity(r) || speed.kind !== 'rate' ? 0 : speed.spread.best
    }),
  )
}

/** The load average exceeded the number of CPUs when the run started, so the timings are suspect. */
export function overloaded(env: BenchReport['environment']): boolean {
  return env.load_average_1m !== null && env.cpu_count !== null && env.load_average_1m > env.cpu_count
}

/** The codecs of a row as "id x tensors", in the order the report lists them. */
export function codecSummary(row: BenchRow): string {
  return row.codecs.map((c) => `${c.codec_id} × ${c.tensors}`).join(', ')
}
