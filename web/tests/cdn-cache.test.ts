// @vitest-environment node
import { createHash } from 'node:crypto'
import { mkdtempSync, readdirSync, truncateSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { cached } from '../e2e/cdn-cache'

const BASE = 'https://cdn.test/pyodide/v1/full/'
const WASM = Buffer.from('\0asm-not-really')
const WHEEL = Buffer.from('a wheel')
const sha256 = (b: Buffer) => createHash('sha256').update(b).digest('hex')
const lock = (digest: string) => Buffer.from(JSON.stringify({ packages: { a: { file_name: 'a-1.whl', sha256: digest } } }))

/** A CDN that serves `files` and records each request. */
function cdn(files: Record<string, Buffer>) {
  const requested: string[] = []
  const download = (async (input: string | URL | Request) => {
    const url = String(input)
    requested.push(url)
    const body = files[url.slice(BASE.length)]
    if (body === undefined) return new Response('no', { status: 404 })
    return new Response(new Uint8Array(body), { headers: { 'content-type': 'application/wasm', 'content-length': String(body.length), 'set-cookie': 'x=1' } })
  }) as typeof fetch
  return { requested, download }
}

const dir = () => mkdtempSync(join(tmpdir(), 'jabara-cdn-cache-'))

describe('the CDN cache of the end-to-end tests', () => {
  it('downloads a file once, then serves it from disk with the headers the browser needs', async () => {
    const d = dir()
    const net = cdn({ 'pyodide.asm.wasm': WASM })
    const first = await cached(`${BASE}pyodide.asm.wasm`, d, { download: net.download })
    const again = await cached(`${BASE}pyodide.asm.wasm`, d, { download: net.download })
    expect(net.requested).toEqual([`${BASE}pyodide.asm.wasm`])
    expect(again.body.equals(WASM)).toBe(true)
    expect(again.headers).toEqual(first.headers)
    expect(again.headers).toEqual({ 'content-type': 'application/wasm' })
  })

  it('downloads again a copy that was cut short on disk', async () => {
    const d = dir()
    const net = cdn({ 'pyodide.asm.wasm': WASM })
    await cached(`${BASE}pyodide.asm.wasm`, d, { download: net.download })
    truncateSync(join(d, readdirSync(d).find((f) => f.endsWith('.body'))!), 3)
    const { body } = await cached(`${BASE}pyodide.asm.wasm`, d, { download: net.download })
    expect(body.equals(WASM)).toBe(true)
    expect(net.requested).toHaveLength(2)
  })

  it('refuses a wheel whose digest is not the one in pyodide-lock.json, and stores nothing for it', async () => {
    const d = dir()
    const net = cdn({ 'a-1.whl': WHEEL, 'pyodide-lock.json': lock(sha256(Buffer.from('another wheel'))) })
    await expect(cached(`${BASE}a-1.whl`, d, { download: net.download })).rejects.toThrow(`${BASE}a-1.whl does not have the sha256`)
    expect(readdirSync(d).filter((f) => !f.endsWith('.tmp'))).toHaveLength(2) // the lock file alone
  })

  it('keeps a wheel whose digest is the one in pyodide-lock.json', async () => {
    const net = cdn({ 'a-1.whl': WHEEL, 'pyodide-lock.json': lock(sha256(WHEEL)) })
    expect((await cached(`${BASE}a-1.whl`, dir(), { download: net.download })).body.equals(WHEEL)).toBe(true)
  })

  it('tries again after a failed attempt, and names the URL and every failure when it gives up', async () => {
    const net = cdn({})
    await expect(cached(`${BASE}gone.zip`, dir(), { download: net.download, attempts: 3 })).rejects.toThrow(
      `could not download ${BASE}gone.zip: HTTP 404; HTTP 404; HTTP 404`,
    )
    expect(net.requested).toHaveLength(3)
  })

  it('gives up an attempt that receives nothing, and the next one can succeed', async () => {
    let calls = 0
    const download = (async (_input: string | URL | Request, init?: RequestInit) => {
      if (++calls === 1) {
        return new Promise<Response>((_, reject) => init!.signal!.addEventListener('abort', () => reject(init!.signal!.reason)))
      }
      return new Response(new Uint8Array(WASM))
    }) as typeof fetch
    const { body } = await cached(`${BASE}stalls-once.wasm`, dir(), { download, attemptMs: 50 })
    expect(body.equals(WASM)).toBe(true)
    expect(calls).toBe(2)
  })

  it('refuses a body shorter than its Content-Length', async () => {
    const download = (async () => new Response(new Uint8Array(WASM), { headers: { 'content-length': String(WASM.length + 1) } })) as typeof fetch
    await expect(cached(`${BASE}short.wasm`, dir(), { download, attempts: 1 })).rejects.toThrow(`${WASM.length} of ${WASM.length + 1} bytes`)
  })
})
