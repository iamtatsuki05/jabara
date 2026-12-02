import { resolve } from 'node:path'
import { test as base } from '@playwright/test'
import { cached } from './cdn-cache'
import { endProbe, routeEvent, startProbe } from './probe'

export { expect } from '@playwright/test'

/** Where the files of the CDN are kept between runs; CI restores and saves this directory. */
export const CDN_CACHE = resolve(import.meta.dirname, '..', '.cache', 'cdn')
const HOSTS = new Set(['cdn.jsdelivr.net'])

/**
 * Every test answers the page's requests to the CDN from a cache on disk, filled by one real download per file, so that
 * one stalled download among the dozens a run makes does not fail a test that is not about downloads. The route is the
 * browser context's: a route a test adds to its page runs first, so a test that blocks or breaks the CDN still does.
 */
export const test = base.extend<{ cdnCache: void; probe: void }>({
  cdnCache: [
    async ({ context }, use) => {
      const failures: string[] = []
      await context.route(
        (url) => HOSTS.has(url.hostname),
        async (route) => {
          if (route.request().method() !== 'GET') return route.fallback()
          const url = route.request().url().replace(/^https:\/\/cdn\.jsdelivr\.net\/pyodide\/v[^/]+\/full\//, 'cdn:')
          const s = Date.now()
          routeEvent('route-start', { url })
          try {
            if (process.env.PROBE_NO_CDN_CACHE) {
              routeEvent('route-fallback', { url })
              return await route.fallback()
            }
            const { headers, body } = await cached(route.request().url(), CDN_CACHE)
            routeEvent('route-cached', { url, ms: Date.now() - s, size: body.length })
            await route.fulfill({ status: 200, headers, body })
            routeEvent('route-fulfilled', { url, ms: Date.now() - s })
          } catch (e) {
            routeEvent('route-error', { url, ms: Date.now() - s, e: String(e).slice(0, 200) })
            failures.push(e instanceof Error ? e.message : String(e))
            await route.abort()
          }
        },
      )
      await use()
      if (failures.length) throw new Error(`the CDN cache could not serve the page:\n${failures.join('\n')}`)
    },
    { auto: true },
  ],
  probe: [
    async ({ context, page }, use, testInfo) => {
      const probe = await startProbe(context, page)
      await use()
      await endProbe(probe, page, testInfo, Number(process.env.PROBE_SLOW_MS ?? 20_000))
    },
    { auto: true },
  ],
})
