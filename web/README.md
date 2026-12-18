# Jabara site

Astro builds the project page, results viewer (`results/`), and live demo (`demo/`) as static pages. Run the commands below from `web/`. Start with `npm ci` and `npm run dev`. For a local build with documentation, see [Preview the build](#preview-the-build).

```bash
npm ci
npm run dev          # development server at /
npm test             # unit tests
npm run e2e          # builds, checks the links, then runs the browser tests in Chromium
npm run e2e:all      # the same in Chromium, Firefox, and WebKit, as CI does
npm run icons        # renders the PNG icons and og.png from public/favicon.svg and the fonts (outputs are committed)
```

## Source layout

Edit pages in `src/pages/`. The demo and results viewer load their own TypeScript modules.

- `src/layouts/Base.astro` defines the shared navigation, footer, and page metadata. It also sets icons, the manifest, canonical URL, and Open Graph and Twitter tags.
- `src/style.css` holds shared styles and design tokens.

## Browser tests

The tests in `e2e/` run in Chromium, Firefox, and WebKit, one Playwright project each. Install the browsers with
`npx playwright install chromium firefox webkit`. `npm run e2e` runs Chromium alone, because the tests run one at a
time and three browsers take three times as long. `npm run e2e:all` runs the set CI runs. To run one browser, pass its
project, for example `npm run build && npx playwright test --project=webkit`. CI runs each browser in a job of its
own against the build at `/`, the one Pages deploys.

### CDN cache

The demo tests answer the page's requests to cdn.jsdelivr.net from `.cache/cdn/` (`e2e/cdn-fixture.ts`). A file missing
there is downloaded once, from the real address, and kept with its size and SHA-256; a wheel must also match the digest
in Pyodide's `pyodide-lock.json`. A copy that no longer matches is downloaded again. The page's code is unchanged: it
still fetches from the CDN, verifies the wheels, and counts the bytes as they arrive. A test that blocks or breaks the
CDN adds its own route to the page, which runs before the cache. CI keeps the directory between runs under a key of
`src/demo/pyodide.json` and `e2e/cdn-cache.ts`. Delete the directory to download everything again.

### Failure traces

A test that fails also leaves `load-trace.json` beside its screenshot (`e2e/load-trace.ts`). It records the messages
between the page and its workers (numbered in the order they start), every request with the ones still pending at the
end, the CDN route's calls, and each worker's fetches and WebAssembly instantiations. All times are milliseconds since the
test started. When a load step lasts over 10 s, it also records the time since the worker's event loop last ran and, on
Linux, the browser's threads with their CPU time. A passing test writes nothing. What it cannot see: in WebKit,
Playwright reports `worker closed` at `terminate()`, although a worker busy in WebAssembly keeps running until its page
closes (measured in CI); and a worker's log has no module imports, so Pyodide's own script shows only as a request and
a CDN route call, nor anything from before its hook is installed, a few milliseconds after the worker starts.

### Browser differences

A few tests differ by browser:

- The layout tests read the browser's own layout-shift scores only in Chromium, the one browser that reports them. In
  every browser the page also scores each frame from the first paint itself, with the formula of the Layout Instability
  spec (`e2e/shifts.ts`), against the same budget.
- The copy test grants the clipboard permissions each browser knows: both in Chromium, `clipboard-read` in WebKit, and
  none in Firefox, which lets a page read what its own origin wrote.
- WebKit on macOS moves Tab only between text fields and elements with a tabindex unless Option is held, as Safari does,
  so there the keyboard tests press Option+Tab (`e2e/keyboard.ts`).
- The dropped-folder test runs only in Chromium, because Playwright can drop a folder only through Chromium's DevTools
  protocol.
- The unreadable-file test changes the picked file on disk in Chromium, which then refuses to read it. Firefox and
  WebKit read the changed bytes, so there the test deletes the file instead.

## Demo

The demo runs the library in the browser through Pyodide, single-threaded in a module Web Worker. It needs no
cross-origin isolation, so it works without the response headers that GitHub Pages cannot set.

### Custom codecs

The visitor can also write a codec and run it (`src/components/CustomCodec.astro`, `src/demo/custom-codec.ts`). The
editor starts with the codec class of `examples/extend/custom_codec.py`, which `scripts/gen_site_data.py` writes to
`src/demo/example-codec.generated.ts`. On Run, the worker reads the input, runs the code as the module `my_codec`
(`define` in `src/demo/demo_compare.py`), and adds every codec the code registers to the comparison. When the code runs
longer than `CODE_SECONDS` at a stretch, the page stops the worker and starts the runtime again. `localStorage` keeps
the editor's text, which only refills the editor. Nothing runs it until the visitor presses Run.

## Other pages and generated files

The results viewer reads `public/data/`: the measured reports, which `scripts/publish_report.py` copies unchanged from
the output of the report stage (see `scripts/llm/README.md` at the repository root), and one synthetic report, listed
last. `manifest.json` labels each report, and the page shows the label, the machine, and the software of each one.

`index.html` is not a page. It holds the blocks that `scripts/gen_site_data.py` generates from the library (the install
lines, the three code samples, the codec table), and `src/pages/index.astro` places them.

The About page (`about/`) says what Jabara is, how a checkpoint becomes an archive, what it does not do, and how to cite
it. It reads the package version from `../pyproject.toml` at build time (`src/package-version.ts`).

The Updates page (`updates/`) and the RSS feed list the `updates` content collection: one Markdown file per entry in
`src/content/updates/`, dated by the merge of the last pull request it names. To add an entry, add a file there.

### Crawlers and agents

Files for crawlers and agents:

- `rss.xml`, built from the `updates` collection by `src/pages/rss.xml.ts`.
- `sitemap.xml`, written by `scripts/assemble-site.mjs`, because only the assembled site holds the documentation pages.
  Every page links it with `<link rel="sitemap">`.
- `robots.txt`, in `public/`. It names the sitemap. The site is served at the root of its host, where crawlers read it.
- `llms.txt`, in `public/`, written by hand: a summary and a link to every page of the site and of the English
  documentation. `check-surfaces.mjs` fails when it does not link an English documentation page.
- `llms-full.txt`, built by `src/pages/llms-full.txt.ts` from the Markdown sources in `../docs/`, in toctree order,
  with each `{include}` and `{literalinclude}` replaced by its file.
- JSON-LD in the head of every page except the 404 page, from `src/structured-data.ts`.

## Look and links

The text is set in BIZ UDPGothic, bundled from the `@fontsource/biz-udpgothic` package, and code in JetBrains Mono,
served from `public/fonts/`. Both fonts are under the SIL Open Font License. `fonts.css`, written by
`src/pages/fonts.css.ts`, declares the same font faces at a fixed address for the documentation and names the same
files, so the site and the documentation share every download. The site loads nothing from a third-party host except
Pyodide from cdn.jsdelivr.net.

### Theme and highlighting

The colours are tokens on `:root` in `src/style.css`, each written as `light-dark(<light>, <dark>)`. The page follows
the system setting. The theme switch in the header stores a choice in `localStorage`, and `src/theme-init.js`, inlined
at the top of every head, applies it before the first paint. `tests/contrast.test.ts` checks every text and control
colour pair against WCAG in both themes. Shiki highlights code blocks at build time, through Astro's `<Code>`, with
`src/code-theme.ts`, whose colours are the same tokens. Icons come from Lucide (`lucide`, ISC license) and are drawn
inline by `src/icons.ts`.

### Link behavior

A link that leaves the Astro pages (the documentation, GitHub), and every link in the body of the project page and the
demo, is a `<NewTabLink>` (`src/components/NewTabLink.astro`). It opens in a new tab, shows the external-link icon, and
is announced as such to assistive technology through `#new-tab-hint` in the layout. Links between the Astro pages in
the header stay in the tab.

## Deployment

`.github/workflows/pages.yml` runs on every push to `main` and on manual dispatch. `ci.yml` itself no longer runs on a
push to `main`. The workflow calls `ci.yml` without the Python jobs (it runs the web app's tests, the documentation
build, and the site checks) and `tests.yml` without the web jobs (it runs the Python tests and linters). The deployment
waits only for `ci.yml`. A failing web test or documentation build stops it. A failing Python test does not, but it
still marks the commit as failed.

The `build` job:

1. builds the wheel and the site with the default base `/`
2. assembles `_site/`: the web build at the root, the Sphinx HTML under `docs/` with the Japanese site in `docs/ja/`,
   an empty `.nojekyll`, and `sitemap.xml`
3. checks the links, serves `_site/` at `/`, and fetches both documentation sites
4. uploads `_site/` as the Pages artifact

Pull requests never deploy. The site is served at `https://jabara.iamtatsuki05.com/`, with the documentation
under `docs/` and its Japanese version under `docs/ja/`.

The site is served at the root of its domain, so the build uses the base `/` (`astro.config.mjs` reads `JABARA_BASE`
and defaults to it). Astro writes the asset URLs of every page as `/assets/...`. `404.html` uses the same root-relative
URLs, because Pages serves it for missing paths at any depth. The links between the other pages stay relative, so that
a page opened from a file can point them at the published site.

The domain is set in the repository's Pages settings. A deployment from a workflow needs no `CNAME` file in the
artifact. The site was served at `https://iamtatsuki05.github.io/jabara/` before it moved; GitHub redirects that
address, and each path under it, to the same path on the domain.

### One-time repository setting

Set the Pages source to GitHub Actions once, before the first run of the workflow:

```bash
gh api -X POST repos/iamtatsuki05/jabara/pages -f build_type=workflow
```

The site is public even when the repository is private. Pages for a private repository needs a paid GitHub plan.

## Preview the build

```bash
npm run build        # builds dist
npm run check:links  # fails on a link that has no file, and on a head tag or icon that is missing
node scripts/serve-site.mjs dist / 4173   # open http://127.0.0.1:4173/
npm run e2e          # builds, checks links, and runs the browser tests in Chromium against that server

# With the documentation built (uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html):
# (and, for the Japanese site: uv run --group docs sphinx-build -W --keep-going -b html docs/ja docs/_build/html/ja)
npm run assemble:site && npm run check:site   # adds docs/, .nojekyll and sitemap.xml, then checks both
                                              # documentation sites and the README links over HTTP,
                                              # and the sitemap, the feed, llms.txt and llms-full.txt
npm run check:external   # fetches the Repository and Design links; skipped offline, a failure when CI=true
```
