import { MIN_CHARTED_BYTES, type BenchReport, type BenchRow } from '../bench'
import { codecOrder, roleOrder } from './codecs'
import { CANDIDATES, groupOf, type Group } from './config'

/** One role of the checkpoint under one codec: its raw bytes and the bytes the codec stored for it. */
export interface Part {
  role: string
  raw: number
  stored: number
}

/** What the round trip of one codec showed, over every tensor it coded. */
export type Verdict =
  /** A lossless codec, and every tensor decoded to the original bytes. */
  | { kind: 'exact' }
  /** A codec that claims to be lossless, and some tensor came back different: a bug the page must not hide. */
  | { kind: 'mismatch'; roles: string[] }
  /** A lossy codec that changed values; the largest absolute error and the role it was in. */
  | { kind: 'changed'; maxAbsErr: number | null; role: string }
  /** A lossy codec that changed no value of this input. */
  | { kind: 'unchanged' }
  /** A decode raised or gave other bytes: the library's message, which names the tensor, and the role it was in. */
  | { kind: 'failed'; error: string; role: string }

export interface CodecResult {
  candidate: string
  group: Exclude<Group, 'unavailable'>
  parts: Part[]
  raw: number
  stored: number
  verdict: Verdict
}

export interface Summary {
  /** The parts of the checkpoint, in the order the page lists roles, with their raw bytes. */
  roles: { role: string; raw: number }[]
  raw: number
  codecs: CodecResult[]
}

const GROUP_ORDER: Group[] = ['lossless', 'delta', 'lossy']

function groupOfRows(candidate: string, rows: BenchRow[]): Exclude<Group, 'unavailable'> {
  const known = CANDIDATES.find((c) => c.id === candidate)
  const group = known?.group ?? groupOf({ id: candidate, lossless: rows.every((r) => r.lossless), needsBase: rows.some((r) => r.needs_base) })
  // A row of a lossy candidate can be lossless (its fallback for a tensor it cannot take); the candidate stays lossy.
  if (rows.some((r) => !r.lossless)) return 'lossy'
  return group === 'unavailable' ? 'lossless' : group
}

function verdictOf(group: CodecResult['group'], rows: BenchRow[]): Verdict {
  const failed = rows.find((r) => r.decode_error !== null)
  if (failed) return { kind: 'failed', error: failed.decode_error!, role: failed.role }
  const changed = rows.filter((r) => !r.bit_exact)
  if (group !== 'lossy') return changed.length ? { kind: 'mismatch', roles: changed.map((r) => r.role) } : { kind: 'exact' }
  if (!changed.length) return { kind: 'unchanged' }
  const worst = changed.reduce((a, b) => ((b.max_abs_err ?? -1) > (a.max_abs_err ?? -1) ? b : a))
  return { kind: 'changed', maxAbsErr: worst.max_abs_err, role: worst.role }
}

/** The report as the page shows it: per candidate, the stored bytes of each role and what the round trip showed. */
export function summarize(report: BenchReport): Summary {
  const roles = [...new Set(report.rows.map((r) => r.role))].sort((a, b) => roleOrder(a) - roleOrder(b))
  const rawOf = new Map(report.rows.map((r) => [r.role, r.raw_bytes]))
  const candidates = [...new Set(report.rows.map((r) => r.candidate))]
  const codecs = candidates.map((candidate): CodecResult => {
    const rows = report.rows.filter((r) => r.candidate === candidate)
    const group = groupOfRows(candidate, rows)
    const parts = roles.flatMap((role) => rows.filter((r) => r.role === role).map((r) => ({ role, raw: r.raw_bytes, stored: r.stored_bytes })))
    return {
      candidate,
      group,
      parts,
      raw: parts.reduce((s, p) => s + p.raw, 0),
      stored: parts.reduce((s, p) => s + p.stored, 0),
      verdict: verdictOf(group, rows),
    }
  })
  codecs.sort((a, b) => GROUP_ORDER.indexOf(a.group) - GROUP_ORDER.indexOf(b.group) || codecOrder(a.candidate) - codecOrder(b.candidate))
  const parts = roles.map((role) => ({ role, raw: rawOf.get(role)! }))
  return { roles: parts, raw: parts.reduce((s, p) => s + p.raw, 0), codecs }
}

/** The roles large enough to chart on their own; a percentage of a few bytes says nothing about a codec. */
export const chartedRoles = (s: Summary): string[] => s.roles.filter((r) => r.raw >= MIN_CHARTED_BYTES).map((r) => r.role)

/** One bar of the chart: the parts it stacks, and the raw size it is measured against. */
export interface Bar {
  result: CodecResult
  parts: Part[]
  raw: number
  stored: number
}

/**
 * The bars for the whole checkpoint (`role` null) or for one role. `scale` is the byte count a full track stands for:
 * the raw size, or the largest stored size when a codec stored more than the raw bytes.
 */
export function bars(s: Summary, role: string | null): { bars: Bar[]; scale: number; raw: number } {
  const list = s.codecs.map((result): Bar => {
    const parts = role === null ? result.parts : result.parts.filter((p) => p.role === role)
    return { result, parts, raw: parts.reduce((t, p) => t + p.raw, 0), stored: parts.reduce((t, p) => t + p.stored, 0) }
  })
  const raw = role === null ? s.raw : (s.roles.find((r) => r.role === role)?.raw ?? 0)
  return { bars: list, raw, scale: Math.max(raw, ...list.map((b) => b.stored)) }
}
