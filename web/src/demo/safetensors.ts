import { MAX_FILE_BYTES, MAX_TENSOR_VALUES } from './config'
import type { DemoError } from './errors'
import { rolesFor } from './roles'

/** Check the size before the file is read. */
export function checkSize(size: number): DemoError | null {
  return size > MAX_FILE_BYTES ? { code: 'file-too-large', detail: `${size} bytes` } : null
}

const notSafetensors = (detail: string): DemoError => ({ code: 'not-safetensors', detail })

/** The most header bytes the page will parse; the reference implementation allows 100 MB, a checkpoint needs far less. */
const MAX_HEADER_BYTES = 16 * 2 ** 20

export interface Tensor {
  name: string
  /** The product of the shape, or 0 when the header gives no valid shape: the library refuses such a file. */
  values: number
}

const valuesOf = (entry: unknown): number => {
  const shape = (entry as { shape?: unknown } | null)?.shape
  if (!Array.isArray(shape) || !shape.every((d) => Number.isSafeInteger(d) && d >= 0)) return 0
  return shape.reduce((a: number, d: number) => a * d, 1)
}

/**
 * The tensors in the header of a safetensors file: eight bytes of little-endian length, then that many bytes of
 * JSON. `head` holds the file's first bytes, at least the eight and the header when the file has that many. Returns
 * an error when the bytes cannot be a safetensors file. The library checks the rest when it reads the file.
 */
export function readHeader(head: Uint8Array, size: number): Tensor[] | DemoError {
  if (size < 8 || head.length < 8) return notSafetensors('shorter than the 8-byte header length')
  const length = new DataView(head.buffer, head.byteOffset, 8).getBigUint64(0, true)
  if (length > BigInt(Math.min(size - 8, MAX_HEADER_BYTES))) return notSafetensors('the header length does not fit the file')
  const end = 8 + Number(length)
  if (head.length < end) return notSafetensors('the header is cut short')
  let parsed: unknown
  try {
    parsed = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(head.subarray(8, end)))
  } catch {
    return notSafetensors('the header is not JSON')
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return notSafetensors('the header is not a JSON object')
  return Object.entries(parsed)
    .filter(([k]) => k !== '__metadata__')
    .map(([name, entry]) => ({ name, values: valuesOf(entry) }))
}

export interface Picked {
  name: string
  size: number
  roles: Record<string, string>
}

/**
 * Validate a file the visitor picked: size first, without reading it, then the header only, which must list no
 * tensor of more than MAX_TENSOR_VALUES values. A read the browser refuses, as for a dropped folder (`NotFoundError`)
 * or a file changed since it was picked (`NotReadableError`), becomes `unreadable-file`.
 */
export async function inspect(file: Blob & { name: string }): Promise<Picked | DemoError> {
  const tooLarge = checkSize(file.size)
  if (tooLarge) return tooLarge
  let head: Uint8Array
  try {
    const prefix = new Uint8Array(await file.slice(0, 8).arrayBuffer())
    const size = prefix.length < 8 ? 0 : Number(new DataView(prefix.buffer).getBigUint64(0, true))
    head = new Uint8Array(await file.slice(0, Math.min(file.size, 8 + Math.min(size, MAX_HEADER_BYTES))).arrayBuffer())
  } catch (e) {
    return { code: 'unreadable-file', detail: e instanceof Error ? `${e.name}: ${e.message}` : String(e) }
  }
  const tensors = readHeader(head, file.size)
  if (!Array.isArray(tensors)) return tensors
  const largest = tensors.reduce<Tensor | null>((a, t) => (a === null || t.values > a.values ? t : a), null)
  if (largest && largest.values > MAX_TENSOR_VALUES) return { code: 'tensor-too-large', detail: `${largest.name}: ${largest.values.toLocaleString('en')} values` }
  return { name: file.name, size: file.size, roles: rolesFor(tensors.map((t) => t.name)) }
}

export const isError = (v: Picked | DemoError): v is DemoError => 'code' in v
