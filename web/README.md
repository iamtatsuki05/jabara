# Jabara site

The project page, the results viewer (`results/`), and the live demo (`demo/`), built with Astro into static pages.
The pages live in `src/pages/`, share the layout in `src/layouts/Base.astro` (the navigation, the footer, and the
head: icons, manifest, canonical URL, Open Graph and Twitter tags), and one stylesheet, `src/style.css`, which holds
the design tokens. The demo and the results viewer are plain TypeScript modules that each page loads. The demo runs
the library in the browser through Pyodide, single-threaded in a module Web Worker. It needs no cross-origin
isolation, so it works without response headers that GitHub Pages cannot set.

`index.html` is not a page: it holds the blocks that `scripts/gen_site_data.py` generates from the library (the
install lines, the three code samples, the codec table), and `src/pages/index.astro` places them.

```bash
npm ci
npm run dev          # development server at /
npm test             # unit tests
npm run e2e          # builds, then runs the demo test at / and again under /jabara/
npm run icons        # renders the PNG icons and og.png from public/favicon.svg and the fonts (outputs are committed)
```

## Deployment

`.github/workflows/pages.yml` runs on every push to `main` and on manual dispatch. It first calls `ci.yml` (the
test suite and the documentation build), so a failing `main` does not deploy, and `ci.yml` itself no longer runs on
a push to `main`. The `build` job then builds the wheel and the site with `JABARA_BASE=/<repository>/`, assembles
`_site/` (the web build at the root, the Sphinx html under `docs/` with the Japanese site in `docs/ja/`, and an
empty `.nojekyll`), checks the links, serves `_site/` under the base path and fetches both documentation sites, and
uploads `_site/` as the Pages artifact. Pull requests never deploy. The site is served at
`https://iamtatsuki05.github.io/jabara/`, the documentation at `https://iamtatsuki05.github.io/jabara/docs/` and
its Japanese version at `https://iamtatsuki05.github.io/jabara/docs/ja/`.

`JABARA_BASE` is read by `astro.config.mjs`. Unset, it is `/`, which is how local development and the default tests
run. With it set, Astro writes the asset URLs of every page as `/<repository>/assets/...`, and `404.html` takes its
links from the same base, because Pages serves it for missing paths at any depth. The links between the other pages
stay relative, so that a page opened from a file can point them at the published site.

The text is set in BIZ UDPGothic, bundled from the `@fontsource/biz-udpgothic` package, and code in JetBrains Mono, served
from `public/fonts/`; both come with the SIL Open Font License. The site loads nothing from a third-party host except
Pyodide from cdn.jsdelivr.net.

The colours are tokens on `:root` in `src/style.css`, each written as `light-dark(<light>, <dark>)`. The page follows
the system's setting; the theme switch in the header stores a choice in `localStorage`, and `src/theme-init.js`, inlined
at the top of every head, applies it before the first paint. `tests/contrast.test.ts` measures every text and control
colour pair against WCAG in both themes. Code blocks are highlighted at build time by Shiki, through Astro's `<Code>`,
with `src/code-theme.ts`, whose colours are the same tokens. Icons come from Lucide (`lucide`, ISC license), drawn inline
by `src/icons.ts`.

A link that leaves the Astro pages (the documentation, GitHub), and every link in the body of the project page and the
demo, is a `<NewTabLink>` (`src/components/NewTabLink.astro`): it opens in a new tab, shows the external-link icon, and
is described as such to assistive technology by `#new-tab-hint` in the layout. Links between the Astro pages in the
header stay in the tab.

### One-time repository setting

The Pages source is GitHub Actions. Apply it once, before the first run of the workflow:

```bash
gh api -X POST repos/iamtatsuki05/jabara/pages -f build_type=workflow
```

The site is public even when the repository is private, and Pages for a private repository needs a paid GitHub plan.

## Preview the base-path build

```bash
npm run build:base   # builds dist-base with base /jabara/
npm run check:links  # fails on a link that leaves /jabara/ or has no file, and on a head tag or icon that is missing
node scripts/serve-subpath.mjs dist-base /jabara/ 4173   # open http://127.0.0.1:4173/jabara/
npm run e2e:base     # builds, checks links, and runs the demo test against that server

# With the documentation built (uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html):
# (and, for the Japanese site: uv run --group docs sphinx-build -W --keep-going -b html docs/ja docs/_build/html/ja)
npm run assemble:site && npm run check:site   # adds docs/ and .nojekyll, then checks both documentation sites and
                                              # the README links over HTTP under /jabara/
npm run check:external   # fetches the Repository and Design links; skipped offline, a failure when CI=true
```
