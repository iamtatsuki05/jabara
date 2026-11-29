/// <reference types="vitest/config" />
import { getViteConfig } from 'astro/config'

// Astro's Vite config, so that a test can render a page from its .astro source (tests/render-pages.ts).
export default getViteConfig({
  test: {
    environment: 'jsdom',
    include: ['tests/**/*.test.ts'],
    globalSetup: ['tests/render-pages.ts'],
  },
})
