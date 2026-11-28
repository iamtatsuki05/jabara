import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

const ROOT = dirname(fileURLToPath(import.meta.url))

// base './' so the built site works from any path (GitHub Pages project sites live under /<repo>/).
export default defineConfig({
  base: './',
  // The demo's Web Worker is a module worker: it imports Pyodide from its CDN with a dynamic import().
  worker: { format: 'es' },
  build: {
    target: 'es2022',
    rollupOptions: {
      // Three pages: the project page at the site root, the results viewer under /results/, the demo under /demo/.
      input: {
        main: resolve(ROOT, 'index.html'),
        results: resolve(ROOT, 'results/index.html'),
        demo: resolve(ROOT, 'demo/index.html'),
      },
    },
  },
})
