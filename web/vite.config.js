import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

const ROOT = dirname(fileURLToPath(import.meta.url))

// base './' so the built site works from any path (GitHub Pages project sites live under /<repo>/).
export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    rollupOptions: {
      // Two pages: the project page at the site root and the results viewer under /results/.
      input: {
        main: resolve(ROOT, 'index.html'),
        results: resolve(ROOT, 'results/index.html'),
      },
    },
  },
})
