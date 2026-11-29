import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

const ROOT = dirname(fileURLToPath(import.meta.url))

// JABARA_BASE is the one place the deployment path is set: the Pages workflow passes /<repository>/ so that the
// shared 404.html can load its assets from any depth. The default './' keeps every page relative for local use.
const BASE = process.env.JABARA_BASE || './'

export default defineConfig({
  base: BASE,
  // The demo's Web Worker is a module worker: it imports Pyodide from its CDN with a dynamic import().
  worker: { format: 'es' },
  build: {
    target: 'es2022',
    rollupOptions: {
      // Three pages: the project page at the site root, the results viewer under /results/, the demo under /demo/, and the 404 page GitHub Pages serves for any missing path.
      input: {
        main: resolve(ROOT, 'index.html'),
        results: resolve(ROOT, 'results/index.html'),
        demo: resolve(ROOT, 'demo/index.html'),
        notFound: resolve(ROOT, '404.html'),
      },
    },
  },
})
