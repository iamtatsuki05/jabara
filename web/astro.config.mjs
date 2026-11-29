import { defineConfig } from 'astro/config'

// JABARA_BASE is the path the build serves its pages and assets under: the Pages workflow passes /<repository>/, so
// that the shared 404.html loads its assets from any depth. The default '/' serves the site at the root for local use.
// The canonical and social URLs name the published site, https://iamtatsuki05.github.io/jabara/, whatever the base.
// JABARA_OUT names the output folder, so that the build under /jabara/ (dist-base) does not overwrite dist.
const base = process.env.JABARA_BASE || '/'

export default defineConfig({
  base,
  outDir: process.env.JABARA_OUT || 'dist',
  trailingSlash: 'ignore',
  build: {
    // The folder the bundles go to keeps the name the site has always used (the end-to-end tests name it too).
    assets: 'assets',
    // Every page links the one stylesheet, so a visitor who moves between pages downloads it once.
    inlineStylesheets: 'never',
  },
  devToolbar: { enabled: false },
  vite: {
    // The demo's Web Worker is a module worker: it imports Pyodide from its CDN with a dynamic import().
    worker: { format: 'es' },
    build: { target: 'es2022' },
  },
})
