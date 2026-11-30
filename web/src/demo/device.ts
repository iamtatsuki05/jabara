import type { BenchReport } from '../bench'
import { PYODIDE_VERSION } from './config'

/** What a page may read about the device it runs on. Every field but `userAgent` is missing in some browsers. */
export interface BrowserInfo {
  userAgent: string
  hardwareConcurrency?: number
  platform?: string
  deviceMemory?: number
  userAgentData?: { platform: string }
}

/** The browser and its version, named by the first token of the user agent that identifies it. */
export function browserName(userAgent: string): string {
  const patterns: [string, RegExp][] = [
    ['Edge', /\bEdg(?:e|A|iOS)?\/([\d.]+)/],
    ['Opera', /\bOPR\/([\d.]+)/],
    ['Firefox', /\b(?:Firefox|FxiOS)\/([\d.]+)/],
    ['Chrome', /\b(?:HeadlessChrome|Chrome|CriOS)\/([\d.]+)/],
    ['Safari', /\bVersion\/([\d.]+).*\bSafari\//],
  ]
  for (const [name, pattern] of patterns) {
    const m = userAgent.match(pattern)
    if (m) return `${name} ${m[1]}`
  }
  return 'not recognised; see the user agent in the table'
}

/** The operating system as the browser names it: User-Agent Client Hints where the browser has them, else `navigator.platform`. */
export function operatingSystem(b: BrowserInfo): string {
  return b.userAgentData?.platform || b.platform || 'not reported'
}

/** What the browser reports about the device. It exposes no processor model, so none is guessed from the user agent. */
export function browserRows(b: BrowserInfo): [string, string][] {
  return [
    ['Browser', browserName(b.userAgent)],
    ['Operating system, as the browser reports it', operatingSystem(b)],
    ['Logical processors, as the browser reports them', b.hardwareConcurrency ? String(b.hardwareConcurrency) : 'not reported'],
    ['Memory, as the browser reports it', b.deviceMemory ? `${b.deviceMemory} GB, rounded by the browser` : 'not reported by this browser'],
    ['Processor model', 'not available in a browser'],
  ]
}

/** What can be known about the device and the runtime that computed a result; `e` is `null` before the first run. */
export function deviceRows(e: BenchReport['environment'] | null, b: BrowserInfo): [string, string][] {
  const later = 'known after the run'
  return [
    ...browserRows(b),
    ['Pyodide', PYODIDE_VERSION],
    ['Python', e?.python ?? later],
    ['Jabara, the wheel that ran', e?.jabara ?? later],
    ['Threads', e ? (e.threads === 1 ? '1: Pyodide runs Python on one thread' : String(e.threads)) : later],
  ]
}
