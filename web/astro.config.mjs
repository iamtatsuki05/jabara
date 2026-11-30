import { defineConfig } from 'astro/config'

// JABARA_BASE is the path the build serves its pages and assets under. The site is published at the root of
// https://jabara.iamtatsuki05.com/, so the default '/' is the base every build and test uses.
// The canonical and social URLs name the published site, whatever the base.
const base = process.env.JABARA_BASE || '/'

export default defineConfig({
  base,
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
