import type { TestProject } from 'vitest/node'
import { experimental_AstroContainer as AstroContainer } from 'astro/container'
import Demo from '../src/pages/demo/index.astro'
import Index from '../src/pages/index.astro'
import Results from '../src/pages/results/index.astro'

/**
 * Render the pages the tests read from their .astro source, as the browser receives them. Astro renders on the
 * server side only, so this runs once before the tests, outside their jsdom environment; a test reads a page with
 * `inject('pages')`.
 */
export default async function setup(project: TestProject): Promise<void> {
  const container = await AstroContainer.create()
  project.provide('pages', {
    index: await container.renderToString(Index),
    demo: await container.renderToString(Demo),
    results: await container.renderToString(Results),
  })
}

declare module 'vitest' {
  export interface ProvidedContext {
    pages: { index: string; demo: string; results: string }
  }
}
