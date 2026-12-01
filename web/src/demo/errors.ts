import { CODE_SECONDS, MAX_FILE_BYTES, MAX_TENSOR_VALUES, MIB, PYODIDE_HOST } from './config'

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
  | CodeErrorCode

/** The ways the visitor's own codec can fail. Each leaves the runtime usable; the time limit restarts it first. */
export type CodeErrorCode =
  | 'codec-syntax'
  | 'codec-raised'
  | 'codec-none'
  | 'codec-duplicate'
  | 'codec-bad-id'
  | 'codec-builtin-id'
  | 'codec-invalid'
  | 'codec-needs-base'
  | 'codec-timeout'

export interface DemoError {
  code: ErrorCode
  /**
   * What the browser or the library said, for the line under the message. Empty when there is nothing to add. For an
   * error of the visitor's code, the traceback trimmed to that code, or the id or class it is about.
   */
  detail: string
  /** The line of the visitor's code the error points at, when there is one. */
  line?: number | null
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

export const isCodeError = (e: DemoError): e is DemoError & { code: CodeErrorCode } => e.code.startsWith('codec-')

/** The time limit stops the worker in the middle of the visitor's code, so the runtime must start again. */
export const restartsRuntime = (e: DemoError): boolean => e.code === 'codec-timeout'

/** One line for an error of the visitor's code: where it points and the last line Python printed. */
export function codeSummary(e: DemoError): string {
  const last = e.detail.trim().split('\n').at(-1) ?? ''
  return [e.line ? `my_codec.py, line ${e.line}` : '', last].filter(Boolean).join(': ')
}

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
        hint: 'A directory cannot be used: pick one .safetensors file. A file that changed on disk after it was picked must be picked again.',
      }
    case 'not-safetensors':
      return {
        title: 'This is not a safetensors file.',
        hint: 'The demo reads files in the .safetensors format. Pick one of those, or use a preset.',
      }
    case 'unsupported-dtype':
      return {
        title: 'This file holds a dtype that Jabara does not support.',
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
    case 'codec-syntax':
      return { title: 'Python could not read your code.', hint: 'Fix the marked line and run again.' }
    case 'codec-raised':
      return {
        title: 'Your code raised an exception.',
        hint: 'The traceback shows the lines of your code it went through. Fix it and run again, or untick "Add my codec" to compare the built-in codecs alone.',
      }
    case 'codec-none':
      return {
        title: 'Your code registered no codec.',
        hint: 'Put @register_codec on a subclass of Codec, as the example does. "Load the example" puts back one that works.',
      }
    case 'codec-duplicate':
      return { title: `Your code registers the id ${e.detail} twice.`, hint: 'Give each codec an id of its own: another name or another version.' }
    case 'codec-bad-id':
      return {
        title: 'A codec in your code has an id the demo cannot use.',
        hint: 'Set id to <name>/<version>, such as bytegroup-lzma/1: letters, digits, dots, hyphens or underscores, a slash, and a whole number.',
      }
    case 'codec-builtin-id':
      return {
        title: `Your codec takes the id ${e.detail}, which a built-in codec already has.`,
        hint: 'The library keeps one codec per id. Give yours a name of its own.',
      }
    case 'codec-invalid':
      return { title: 'A class your code registered is not a codec the library can run.', hint: 'Subclass Codec, set lossless to True or False, and implement encode and decode.' }
    case 'codec-needs-base':
      return {
        title: 'Your codec reads an earlier checkpoint (needs_ref = True), and this input has none.',
        hint: 'Choose a bundled checkpoint that has an earlier step, or set needs_ref to False.',
      }
    case 'codec-timeout':
      return {
        title: `Your code ran for more than ${CODE_SECONDS} s, so the page stopped it.`,
        hint: 'The runtime starts again by itself; then you can run again, with or without your codec. Look for a loop that does not end. A slow codec on a large file can also take this long: try a bundled checkpoint.',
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
