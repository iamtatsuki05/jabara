import { MAX_FILE_BYTES, MAX_TENSOR_VALUES, MIB, PYODIDE_HOST } from './config'

/** Every way the demo can fail, each with a message that says what to do. */
export type ErrorCode =
  | 'unsupported-browser'
  | 'offline'
  | 'runtime-load'
  | 'library-install'
  | 'stalled'
  | 'file-too-large'
  | 'tensor-too-large'
  | 'unreadable-file'
  | 'not-safetensors'
  | 'unsupported-dtype'
  | 'checkpoint-download'
  | 'out-of-memory'
  | 'run-failed'
  | 'worker-failed'
  | 'no-file'
  | 'no-codec'
  | 'no-presets'

export interface DemoError {
  code: ErrorCode
  /** What the browser or the library said, for the line under the message. Empty when there is nothing to add. */
  detail: string
}

/**
 * A fatal error leaves the runtime unusable, so the page offers to load it again. Any other error leaves it ready
 * and the visitor can choose something else and run again.
 */
const FATAL: ReadonlySet<ErrorCode> = new Set([
  'unsupported-browser',
  'offline',
  'runtime-load',
  'library-install',
  'stalled',
  'out-of-memory',
  'worker-failed',
])

export const isFatal = (e: DemoError): boolean => FATAL.has(e.code)

export interface Message {
  title: string
  hint: string
}

const limit = `${MAX_FILE_BYTES / MIB} MiB`

export function messageFor(e: DemoError): Message {
  switch (e.code) {
    case 'unsupported-browser':
      return {
        title: 'This browser cannot run the demo.',
        hint: 'It needs WebAssembly and module Web Workers. Use a current version of Chrome, Edge, Firefox, or Safari.',
      }
    case 'offline':
      return {
        title: 'The library could not be downloaded because the device is offline.',
        hint: `Connect to the network and press the button again. The download comes from ${PYODIDE_HOST} and from this site.`,
      }
    case 'runtime-load':
      return {
        title: 'The Python runtime did not load.',
        hint: `The download from ${PYODIDE_HOST} failed. Check the connection and any content blocker, then try again.`,
      }
    case 'library-install':
      return {
        title: 'The Jabara library did not install.',
        hint: 'The wheel is served from this site. Reload the page and try again; if it keeps failing, open an issue.',
      }
    case 'stalled':
      return {
        title: 'The page stopped getting progress and gave up.',
        hint: 'The connection may be slow or blocked. Reload the page and try again.',
      }
    case 'file-too-large':
      return {
        title: `This file is larger than the demo accepts (${limit}).`,
        hint: 'The file was not read. Pick a smaller one, or use the Python library on your own machine for a full checkpoint.',
      }
    case 'tensor-too-large':
      return {
        title: `A tensor in this file holds more values than the demo accepts (${MAX_TENSOR_VALUES.toLocaleString('en')}).`,
        hint: 'Only the header was read. Pick a file with smaller tensors, or use the Python library on your own machine for a full checkpoint.',
      }
    case 'unreadable-file':
      return {
        title: 'The browser could not read this file.',
        hint: 'A folder cannot be used: pick one .safetensors file. A file that changed on disk after it was picked must be picked again.',
      }
    case 'not-safetensors':
      return {
        title: 'This is not a safetensors file.',
        hint: 'The demo reads files in the .safetensors format. Pick one of those, or use a preset.',
      }
    case 'unsupported-dtype':
      return {
        title: 'This file holds a tensor type Jabara does not carry.',
        hint: 'Jabara reads the integer, float, bfloat16, and complex types of safetensors. Pick another file, or use a preset.',
      }
    case 'checkpoint-download':
      return {
        title: 'The checkpoint could not be downloaded.',
        hint: 'It comes from this site. Check the connection and run again, or choose your own file under "Your own file".',
      }
    case 'out-of-memory':
      return {
        title: 'The browser ran out of memory.',
        hint: 'The runtime was stopped. Press Try again with a smaller file or fewer codecs.',
      }
    case 'run-failed':
      return { title: 'The comparison failed.', hint: 'The details are below. Change the choice and run again.' }
    case 'worker-failed':
      return {
        title: 'The background worker that runs the library stopped.',
        hint: 'Reload the page and try again. A content blocker or a strict privacy setting can stop workers on a site.',
      }
    case 'no-file':
      return {
        title: 'No file is chosen yet.',
        hint: 'Choose a .safetensors file or drop one on the page, or pick one of the bundled checkpoints.',
      }
    case 'no-codec':
      return { title: 'No codec is ticked.', hint: 'Tick at least one codec in the list under the button, then run again.' }
    case 'no-presets':
      return {
        title: 'The bundled checkpoints could not be listed.',
        hint: 'Reload the page. Your own .safetensors file still works: choose it under "Your own file".',
      }
  }
}

/** The last line of a Python traceback, or the whole text when it has one line. */
const lastLine = (text: string): string => text.trim().split('\n').at(-1) ?? ''

/**
 * Name the failure of a worker step from the error it threw. `step` says what the worker was doing, because the
 * same `TypeError: Failed to fetch` means a failed runtime download in one step and a failed preset download in
 * another.
 */
export function classify(err: unknown, step: 'runtime' | 'library' | 'download' | 'run', online: boolean): DemoError {
  const text = err instanceof Error ? `${err.name}: ${err.message}` : String(err)
  const detail = lastLine(text)
  if (/out of memory|MemoryError|Cannot enlarge memory|memory access out of bounds|Array buffer allocation failed|Invalid array length|could not allocate/i.test(text)) {
    return { code: 'out-of-memory', detail }
  }
  if (step === 'run') {
    if (/unsupported dtype/i.test(text)) return { code: 'unsupported-dtype', detail }
    if (/ArchiveFormatError|not a valid safetensors/i.test(text)) return { code: 'not-safetensors', detail }
  }
  if (step !== 'run' && !online) return { code: 'offline', detail }
  if (step === 'runtime') return { code: 'runtime-load', detail }
  if (step === 'library') return { code: 'library-install', detail }
  if (step === 'download') return { code: 'checkpoint-download', detail }
  return { code: 'run-failed', detail }
}
