/**
 * A `fetch` that calls `onBytes` with the size of each chunk of a response body as it arrives. Pyodide downloads the
 * runtime and its packages with the global `fetch`; counting their bytes lets the page tell a slow download, which
 * keeps receiving bytes, from a stalled one.
 */
export function countingFetch(upstream: typeof fetch, onBytes: (n: number) => void): typeof fetch {
  return async (input, init) => {
    const response = await upstream(input, init)
    if (response.body === null) return response
    const counted = response.body.pipeThrough(
      new TransformStream<Uint8Array, Uint8Array>({
        transform(chunk, controller) {
          onBytes(chunk.byteLength)
          controller.enqueue(chunk)
        },
      }),
    )
    return new Response(counted, { status: response.status, statusText: response.statusText, headers: response.headers })
  }
}
