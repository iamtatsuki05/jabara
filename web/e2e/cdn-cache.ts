import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'

/** A response of the CDN as the browser is given it: the body, and the headers that decide how the browser treats it. */
export interface Entry {
  headers: Record<string, string>
  body: Buffer
}

interface Meta {
  url: string
  headers: Record<string, string>
  size: number
  sha256: string
}

export interface Options {
  /** How the file is downloaded on a miss; tests pass a fake. */
  download?: typeof fetch
  attempts?: number
  /** Each attempt, body included, is given up after this long. */
  attemptMs?: number
}

// Content type: the browser compiles `application/wasm` as it streams and runs a module only with a script type. CORS
// and CORP: the worker loads the files from another origin. Hop-by-hop, encoding and per-request headers are left out.
const KEPT = [
  'content-type',
  'access-control-allow-origin',
  'access-control-expose-headers',
  'cross-origin-resource-policy',
  'timing-allow-origin',
  'x-content-type-options',
]

const sha256 = (data: Buffer) => createHash('sha256').update(data).digest('hex')
const inflight = new Map<string, Promise<Entry>>()

/**
 * The file at `url`, read from `dir` when a copy is there and still has the size and digest recorded when it was
 * downloaded, otherwise downloaded once and stored. A wheel must also have the digest that Pyodide's lock file, from the
 * same directory of the CDN, gives for it.
 */
export function cached(url: string, dir: string, options: Options = {}): Promise<Entry> {
  const key = join(dir, url)
  let pending = inflight.get(key)
  if (pending === undefined) {
    pending = load(url, dir, options).finally(() => inflight.delete(key))
    inflight.set(key, pending)
  }
  return pending
}

async function load(url: string, dir: string, options: Options): Promise<Entry> {
  const path = join(dir, sha256(Buffer.from(url)))
  const stored = read(path, url)
  if (stored) return stored
  const { headers, body } = await download(url, options)
  if (url.endsWith('.whl')) await checkLocked(url, body, dir, options)
  const meta: Meta = { url, headers, size: body.length, sha256: sha256(body) }
  mkdirSync(dir, { recursive: true })
  // Body first, then the record that vouches for it, each by rename: a reader sees a whole entry or none.
  const tmp = `${path}.${process.pid}.tmp`
  writeFileSync(tmp, body)
  renameSync(tmp, `${path}.body`)
  writeFileSync(tmp, JSON.stringify(meta))
  renameSync(tmp, `${path}.json`)
  return { headers, body }
}

function read(path: string, url: string): Entry | null {
  let meta: Meta
  let body: Buffer
  try {
    meta = JSON.parse(readFileSync(`${path}.json`, 'utf8')) as Meta
    body = readFileSync(`${path}.body`)
  } catch {
    return null
  }
  if (meta.url === url && body.length === meta.size && sha256(body) === meta.sha256) return { headers: meta.headers, body }
  console.warn(`cdn cache: the copy of ${url} does not match its record (${body.length} of ${meta.size} bytes); downloading it again`)
  return null
}

async function download(url: string, { download = fetch, attempts = 3, attemptMs = 60_000 }: Options): Promise<Entry> {
  const failures: string[] = []
  for (let i = 0; i < attempts; i++) {
    try {
      // Identity encoding, so that Content-Length is the size of the body read here.
      const response = await download(url, { headers: { 'accept-encoding': 'identity' }, signal: AbortSignal.timeout(attemptMs) })
      if (response.status !== 200) throw new Error(`HTTP ${response.status}`)
      const body = Buffer.from(await response.arrayBuffer())
      const length = response.headers.get('content-length')
      if (length !== null && Number(length) !== body.length) throw new Error(`${body.length} of ${length} bytes`)
      const headers = Object.fromEntries(KEPT.flatMap((h) => (response.headers.has(h) ? [[h, response.headers.get(h)!]] : [])))
      return { headers, body }
    } catch (e) {
      failures.push(e instanceof Error ? e.message : String(e))
    }
  }
  throw new Error(`could not download ${url}: ${failures.join('; ')}`)
}

async function checkLocked(url: string, body: Buffer, dir: string, options: Options): Promise<void> {
  const lock = JSON.parse((await cached(new URL('pyodide-lock.json', url).href, dir, options)).body.toString('utf8')) as {
    packages: Record<string, { file_name: string; sha256: string }>
  }
  const file = basename(new URL(url).pathname)
  const entry = Object.values(lock.packages).find((p) => p.file_name === file)
  if (entry === undefined) throw new Error(`${url} is not in pyodide-lock.json`)
  if (sha256(body) !== entry.sha256) throw new Error(`${url} does not have the sha256 pyodide-lock.json gives`)
}
