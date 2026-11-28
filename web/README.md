# Jabara site

The project page, the results viewer (`results/`), and the live demo (`demo/`). The demo runs the library in the
browser through Pyodide, single-threaded in a module Web Worker. It needs no cross-origin isolation, so it works
without response headers that GitHub Pages cannot set.

```bash
npm ci
npm run dev          # development server at /
npm test             # unit tests
npm run e2e          # builds, then runs the demo test at / and again under /jabara/
```

## Deployment

`.github/workflows/pages.yml` runs on every push to `main` and on manual dispatch. It type-checks, tests, builds the
wheel and the site with `JABARA_BASE=/<repository>/`, checks the links, and publishes `web/dist` as the Pages
artifact. Pull requests never deploy. The site is served at `https://iamtatsuki05.github.io/jabara/`.

`JABARA_BASE` is read by `vite.config.js`. Unset, it is `./` and every page is relative, which is how local
development and the default tests run. The only absolute URLs are those in `404.html`, because Pages serves it for
missing paths at any depth. Further parts of the site (for example the Sphinx documentation) are copied into `_site/`
in the "Assemble the site" step of the workflow.

### One-time repository setting

The Pages source is GitHub Actions. Apply it once, before the first run of the workflow:

```bash
gh api -X POST repos/iamtatsuki05/jabara/pages -f build_type=workflow
```

The site is public even when the repository is private.

## Preview the base-path build

```bash
npm run build:base   # builds dist-base with base /jabara/
npm run check:links  # fails on a link that leaves /jabara/ or has no file
node scripts/serve-subpath.mjs dist-base /jabara/ 4173   # open http://127.0.0.1:4173/jabara/
npm run e2e:base     # builds, checks links, and runs the demo test against that server
```
