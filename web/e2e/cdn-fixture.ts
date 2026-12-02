import { resolve } from 'node:path'
import { test as base } from '@playwright/test'
import { cached } from './cdn-cache'

export { expect } from '@playwright/test'

/** Where the files of the CDN are kept between runs; CI restores and saves this directory. */
export const CDN_CACHE = resolve(import.meta.dirname, '..', '.cache', 'cdn')
const HOSTS = new Set(['cdn.jsdelivr.net'])

/**
 * Every test answers the page's requests to the CDN from a cache on disk, filled by one real download per file, so that
 * one stalled download among the dozens a run makes does not fail a test that is not about downloads. The route is the
 * browser context's: a route a test adds to its page runs first, so a test that blocks or breaks the CDN still does.
 */
export const test = base.extend<{ cdnCache: void }>({
  cdnCache: [
    async ({ context }, use) => {
      const failures: string[] = []
      await context.route(
        (url) => HOSTS.has(url.hostname),
        async (route) => {
          if (route.request().method() !== 'GET') return route.fallback()
          try {
            const { headers, body } = await cached(route.request().url(), CDN_CACHE)
            await route.fulfill({ status: 200, headers, body })
          } catch (e) {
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
})
