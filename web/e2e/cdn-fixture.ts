import { resolve } from 'node:path'
import { test as base } from '@playwright/test'
import { cached } from './cdn-cache'
import { short, traceLoad, type LoadTrace } from './load-trace'

export { expect } from '@playwright/test'

/** Where the files of the CDN are kept between runs; CI restores and saves this directory. */
export const CDN_CACHE = resolve(import.meta.dirname, '..', '.cache', 'cdn')
const HOSTS = new Set(['cdn.jsdelivr.net'])

/**
 * Every test answers the page's requests to the CDN from a cache on disk, filled by one real download per file, so that
 * one stalled download among the dozens a run makes does not fail a test that is not about downloads. The route is the
 * browser context's: a route a test adds to its page runs first, so a test that blocks or breaks the CDN still does.
 */
export const test = base.extend<{ loadTrace: LoadTrace; cdnCache: void }>({
  // Attached to a failed test only; see load-trace.ts.
  loadTrace: [
    async ({ context, page }, use, testInfo) => {
      const trace = await traceLoad(context, page)
      await use(trace)
      await trace.attachIfFailed(testInfo)
    },
    { auto: true },
  ],
  cdnCache: [
    async ({ context, loadTrace }, use) => {
      const failures: string[] = []
      await context.route(
        (url) => HOSTS.has(url.hostname),
        async (route) => {
          if (route.request().method() !== 'GET') return route.fallback()
          const url = route.request().url()
          loadTrace.event('route', { url: short(url) })
          try {
            const { headers, body } = await cached(url, CDN_CACHE)
            await route.fulfill({ status: 200, headers, body })
            loadTrace.event('route fulfilled', { url: short(url), bytes: body.length })
          } catch (e) {
            failures.push(e instanceof Error ? e.message : String(e))
            loadTrace.event('route aborted', { url: short(url) })
            await route.abort()
          }
        },
      )
      await use()
      if (failures.length) throw new Error(`the CDN cache could not serve the page:\n${failures.join('\n')}`)
    },
    { auto: true },
  ],
})
