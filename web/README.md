# Jabara site

The project page, the results viewer (`results/`), and the live demo (`demo/`), built with Astro into static pages.
The pages live in `src/pages/`, share the layout in `src/layouts/Base.astro` (the navigation, the footer, and the
head: icons, manifest, canonical URL, Open Graph and Twitter tags), and one stylesheet, `src/style.css`, which holds
the design tokens. The demo and the results viewer are plain TypeScript modules that each page loads. The demo runs
the library in the browser through Pyodide, single-threaded in a module Web Worker. It needs no cross-origin
isolation, so it works without response headers that GitHub Pages cannot set.

The results viewer reads `public/data/`: the measured reports, which `scripts/publish_report.py` copies unchanged from
the output of the report stage (see `scripts/llm/README.md` at the repository root), and one synthetic report, listed
last. `manifest.json` labels each one, and the page shows the label, the machine and the software of each report.

The demo also runs a codec that the visitor writes (`src/components/CustomCodec.astro`, `src/demo/custom-codec.ts`).
The editor starts with the codec class of `examples/extend/custom_codec.py`, which `scripts/gen_site_data.py` writes
to `src/demo/example-codec.generated.ts`. On a press of Run, the worker runs the code as the module `my_codec` after
reading the input (`define` in `src/demo/demo_compare.py`), and every codec it registers joins the comparison. The page
stops the worker when the visitor's code runs longer than `CODE_SECONDS` at a stretch, then starts the runtime again.
The editor's text is kept in `localStorage` and only refills the editor: nothing runs it until the visitor presses Run.

`index.html` is not a page: it holds the blocks that `scripts/gen_site_data.py` generates from the library (the
install lines, the three code samples, the codec table), and `src/pages/index.astro` places them.

The About page (`about/`) says what Jabara is, how a checkpoint becomes an archive, what it does not do, and how to
cite it. It reads the package version from `../pyproject.toml` when the site is built (`src/package-version.ts`). The Updates page (`updates/`) and the RSS feed (`rss.xml`) list the entries of the `updates` content
collection, one Markdown file each in `src/content/updates/`, dated by the merge of the last pull request it names. To
add an entry, add a file there.

Files for crawlers and agents:

- `rss.xml`, built from the `updates` collection by `src/pages/rss.xml.ts`.
- `sitemap.xml`, written by `scripts/assemble-site.mjs`, because only the assembled site holds the documentation pages.
  Every page links it with `<link rel="sitemap">`.
- `robots.txt`, in `public/`. It names the sitemap, but crawlers read `robots.txt` only at the root of a host, and
  this site is served under `/jabara/`.
- `llms.txt`, in `public/`, written by hand: a summary and a link to every page of the site and of the English
  documentation. `check-surfaces.mjs` fails when an English documentation page is not linked from it.
- `llms-full.txt`, built by `src/pages/llms-full.txt.ts` from the Markdown sources in `../docs/`, in toctree order,
  with each `{include}` and `{literalinclude}` replaced by its file.
- JSON-LD in the head of every page but the 404 page, from `src/structured-data.ts`.

```bash
npm ci
npm run dev          # development server at /
npm test             # unit tests
npm run e2e          # builds, then runs the browser tests in Chromium at / and again under /jabara/
npm run e2e:all      # the same, then under /jabara/ in Firefox and WebKit too, as CI does
npm run icons        # renders the PNG icons and og.png from public/favicon.svg and the fonts (outputs are committed)
```

The browser tests in `e2e/` run in Chromium, Firefox, and WebKit, one Playwright project each. `npx playwright install
chromium firefox webkit` installs them. `npm run e2e` runs Chromium alone, because the tests run one at a time and three
browsers take three times as long; `npm run e2e:all` runs the set CI runs. To run one browser, pass its project, for
example `npm run build:base && E2E_BASE=/jabara/ npx playwright test --project=webkit`. CI runs each browser in a job of
its own: every browser against the build under `/jabara/`, the one Pages deploys, and Chromium also at `/`. The base
path decides which URLs resolve, and that does not depend on the browser.

A few tests do not run the same way in every browser:

- The layout tests read the browser's own layout-shift scores only in Chromium, the one browser that reports them.
  In every browser the page also scores each frame from the first paint itself, with the formula of the Layout
  Instability spec (`e2e/shifts.ts`), against the same budget.
- The copy test grants the clipboard permissions each browser knows: both in Chromium, `clipboard-read` in WebKit, none
  in Firefox, which lets a page read what its own origin wrote.
- WebKit on macOS moves Tab only between text fields and elements with a tabindex unless Option is held, as Safari does,
  so there the keyboard tests press Option+Tab (`e2e/keyboard.ts`).
- The dropped-folder test runs only in Chromium. Playwright can drop a folder only through Chromium's DevTools protocol.
- The unreadable-file test changes the picked file on disk in Chromium, which then refuses to read it. Firefox and
  WebKit read the changed bytes, so there the test deletes the file instead.

## Deployment

`.github/workflows/pages.yml` runs on every push to `main` and on manual dispatch. It calls `ci.yml` without the
Python jobs (the web app's tests, the documentation build and the site checks) and `tests.yml` without the web jobs
(the Python tests and linters), and `ci.yml` itself no longer runs on a push to `main`. The deployment waits only for
`ci.yml`: a failing web test or documentation build stops it, a failing Python test does not, though it still marks
the commit as failed. The `build` job builds the wheel and the site with `JABARA_BASE=/<repository>/`, assembles
`_site/` (the web build at the root, the Sphinx html under `docs/` with the Japanese site in `docs/ja/`, an
empty `.nojekyll`, and `sitemap.xml`), checks the links, serves `_site/` under the base path and fetches both documentation sites, and
uploads `_site/` as the Pages artifact. Pull requests never deploy. The site is served at
`https://iamtatsuki05.github.io/jabara/`, the documentation at `https://iamtatsuki05.github.io/jabara/docs/` and
its Japanese version at `https://iamtatsuki05.github.io/jabara/docs/ja/`.

`JABARA_BASE` is read by `astro.config.mjs`. Unset, it is `/`, which is how local development and the default tests
run. With it set, Astro writes the asset URLs of every page as `/<repository>/assets/...`, and `404.html` takes its
links from the same base, because Pages serves it for missing paths at any depth. The links between the other pages
stay relative, so that a page opened from a file can point them at the published site.

The text is set in BIZ UDPGothic, bundled from the `@fontsource/biz-udpgothic` package, and code in JetBrains Mono, served
from `public/fonts/`; both come with the SIL Open Font License. `fonts.css`, written by `src/pages/fonts.css.ts`,
declares the same font faces at an address that does not change, for the documentation, and names the same files, so
the site and the documentation share every download. The site loads nothing from a third-party host except Pyodide
from cdn.jsdelivr.net.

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
npm run e2e:base     # builds, checks links, and runs the browser tests in Chromium against that server

# With the documentation built (uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html):
# (and, for the Japanese site: uv run --group docs sphinx-build -W --keep-going -b html docs/ja docs/_build/html/ja)
npm run assemble:site && npm run check:site   # adds docs/, .nojekyll and sitemap.xml, then checks both
                                              # documentation sites and the README links over HTTP under /jabara/,
                                              # and the sitemap, the feed, llms.txt and llms-full.txt
npm run check:external   # fetches the Repository and Design links; skipped offline, a failure when CI=true
```
