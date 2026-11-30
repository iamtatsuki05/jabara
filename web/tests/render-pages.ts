import type { TestProject } from 'vitest/node'
import { experimental_AstroContainer as AstroContainer } from 'astro/container'
import About from '../src/pages/about/index.astro'
import Demo from '../src/pages/demo/index.astro'
import NewTabLink from '../src/components/NewTabLink.astro'
import Index from '../src/pages/index.astro'
import Results from '../src/pages/results/index.astro'
import Updates from '../src/pages/updates/index.astro'
import NotFound from '../src/pages/404.astro'

/**
 * Render the pages the tests read from their .astro source, as the browser receives them. Astro renders on the
 * server side only, so this runs once before the tests, outside their jsdom environment; a test reads a page with
 * `inject('pages')`.
 */
export default async function setup(project: TestProject): Promise<void> {
  const container = await AstroContainer.create()
  project.provide('pages', {
    about: await container.renderToString(About),
    index: await container.renderToString(Index),
    demo: await container.renderToString(Demo),
    results: await container.renderToString(Results),
    updates: await container.renderToString(Updates),
    notFound: await container.renderToString(NotFound),
    newTabLink: await container.renderToString(NewTabLink, { props: { href: 'https://example.invalid/pull/2' }, slots: { default: '#2' } }),
  })
}

declare module 'vitest' {
  export interface ProvidedContext {
    pages: { about: string; index: string; demo: string; results: string; updates: string; notFound: string; newTabLink: string }
  }
}
