import pins from './pyodide.json'
import { CODECS } from './registry.generated'

export const PYODIDE_VERSION: string = pins.version
export const PYODIDE_PACKAGES: readonly string[] = pins.packages
export const PYODIDE_BASE = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`
export const PYODIDE_HOST = new URL(PYODIDE_BASE).host

/** Rough size of what the load step downloads, for the sentence beside the button. Measured in the end-to-end run. */
export const DOWNLOAD_MB = 12

export const MIB = 2 ** 20

/** The largest `.safetensors` file the page reads. */
export const MAX_FILE_BYTES = 64 * MIB

/**
 * The most values one tensor of a dropped file may hold. The wasm heap grows with the number of values in the
 * largest tensor, whatever its dtype: with all five codecs, one tensor filling a 64 MiB file grew it to 1190 MiB as
 * float32 and to 1948 MiB as float16, and one uint8 tensor of 16 MiB to 902 MiB. With no tensor above this cap, the
 * largest heap measured for a 64 MiB file was 574 MiB, for two float64 tensors at the cap. Measured on a desktop in
 * Chromium; the float32 and the 574 MiB figures were the same in Firefox and WebKit. Each of the three let one
 * WebAssembly memory grow to 4 GiB.
 */
export const MAX_TENSOR_VALUES = 2 ** 22

/** Below this many raw bytes a run repeats three times, so that the chart shows a spread; above it, once. */
export const REPEAT_BELOW_BYTES = 16 * MIB
export const REPEATS_SMALL = 3

/**
 * A best time shorter than this many ticks of the browser's clock is shown as below timer resolution. A time read
 * off a clock is off by up to one tick, so at 20 ticks the error is at most 5%.
 */
export const TIMED_TICKS = 20

/**
 * No sign of progress for this long, neither a byte of a download nor a finished step, means the page reports a
 * failure instead of waiting for ever.
 */
export const STALL_SECONDS = 120

/**
 * The longest the visitor's code may run at a stretch: while it registers its codecs, and while one of them is compared.
 * The example codec took about 7 s on a bundled checkpoint in Chromium on a desktop; a loop that never ends is stopped
 * after this.
 */
export const CODE_SECONDS = 60

/** Codecs the browser build cannot run. `zipnn/1` needs the `zipnn` package, which has no WebAssembly build. */
export const UNAVAILABLE: Readonly<Record<string, string>> = {
  'zipnn/1': 'needs the zipnn package, which has no WebAssembly build',
}

export type Group = 'lossless' | 'delta' | 'lossy' | 'unavailable'

export interface Candidate {
  id: string
  group: Group
}

export function groupOf(codec: { id: string; lossless: boolean; needsBase: boolean }): Group {
  if (Object.hasOwn(UNAVAILABLE, codec.id)) return 'unavailable'
  if (!codec.lossless) return 'lossy'
  return codec.needsBase ? 'delta' : 'lossless'
}

export const CANDIDATES: readonly Candidate[] = CODECS.map((c) => ({ id: c.id, group: groupOf(c) }))
