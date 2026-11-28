import { MAX_FILE_BYTES } from './config'
import type { DemoError } from './errors'
import { rolesFor } from './roles'

/** Check the size before the file is read. */
export function checkSize(size: number): DemoError | null {
  return size > MAX_FILE_BYTES ? { code: 'file-too-large', detail: `${size} bytes` } : null
}

const notSafetensors = (detail: string): DemoError => ({ code: 'not-safetensors', detail })

/** The most header bytes the page will parse; the reference implementation allows 100 MB, a checkpoint needs far less. */
const MAX_HEADER_BYTES = 16 * 2 ** 20

/**
 * The tensor names in the header of a safetensors file: eight bytes of little-endian length, then that many bytes of
 * JSON. `head` holds the file's first bytes, at least the eight and the header when the file has that many. Returns
 * an error when the bytes cannot be a safetensors file. The library checks the rest when it reads the file.
 */
export function readHeader(head: Uint8Array, size: number): string[] | DemoError {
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
  return Object.keys(parsed).filter((k) => k !== '__metadata__')
}

export interface Picked {
  name: string
  size: number
  roles: Record<string, string>
}

/**
 * Validate a file the visitor picked: size first, without reading it, then the header only. A read the browser
 * refuses, as for a dropped folder (`NotFoundError`) or a file changed since it was picked (`NotReadableError`),
 * becomes `unreadable-file`.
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
  const names = readHeader(head, file.size)
  if (!Array.isArray(names)) return names
  return { name: file.name, size: file.size, roles: rolesFor(names) }
}

export const isError = (v: Picked | DemoError): v is DemoError => 'code' in v
