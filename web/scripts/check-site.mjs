// Serve the assembled site under its base path, as GitHub Pages does, and fetch what the link check cannot see:
// the documentation entry page and a deep page load, their stylesheets and scripts return 200, the font files those
// stylesheets name are served under the base and set both sites in the site's fonts, the search index is
// reachable, and the directory redirects behave. Run check-links.mjs on the same directory for the links.
// Usage: node scripts/check-site.mjs <dir> </base/>
import { spawn } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const [dir, base] = process.argv.slice(2)
if (!dir || !base?.startsWith('/') || !base.endsWith('/')) {
  console.error('usage: check-site.mjs <dir> </base/>')
  process.exit(2)
}
const problems = []
const expect = (ok, what) => {
  if (!ok) problems.push(what)
}

expect(existsSync(join(resolve(dir), '.nojekyll')), '.nojekyll is missing from the artifact root')

const freePort = () =>
  new Promise((ok) => {
    const s = createServer().listen(0, '127.0.0.1', () => {
      const { port } = s.address()
      s.close(() => ok(port))
    })
  })
const port = await freePort()
const origin = `http://127.0.0.1:${port}`
const server = spawn(process.execPath, [join(dirname(fileURLToPath(import.meta.url)), 'serve-subpath.mjs'), dir, base, String(port)], { stdio: 'inherit' })

const get = (path) => fetch(`${origin}${path}`, { redirect: 'manual' })
try {
  for (let i = 0; i < 50; i++) {
    try {
      await get(base)
      break
    } catch {
      await new Promise((r) => setTimeout(r, 100))
    }
  }

  // Every file a stylesheet names with url() (the font files) must be served under the base. Returns the font
  // families the stylesheet declares with @font-face.
  const fontFiles = new Set()
  const checkStylesheet = async (sheet, css) => {
    for (const [, , value] of css.matchAll(/url\(\s*(['"]?)([^'")]+)\1\s*\)/g)) {
      if (value.startsWith('data:') || value.startsWith('#')) continue
      const url = new URL(value, sheet)
      expect(url.origin === origin && url.pathname.startsWith(base), `${sheet.pathname}: url(${value}) leaves ${base}`)
      if (url.origin !== origin || fontFiles.has(url.pathname)) continue
      fontFiles.add(url.pathname)
      const res = await get(url.pathname)
      expect(res.status === 200, `${sheet.pathname}: url(${value}) answered ${res.status}`)
    }
    return [...css.matchAll(/@font-face\s*\{[^}]*?font-family:\s*['"]?([^'";}]+)/g)].map(([, family]) => family.trim())
  }

  const loaded = new Map()
  const pageFonts = new Map()
  const loadPage = async (path) => {
    const res = await get(path)
    expect(res.status === 200, `${path} answered ${res.status}`)
    if (res.status !== 200) return ''
    const html = await res.text()
    const families = new Set()
    for (const [, value] of html.matchAll(/<(?:link rel="stylesheet"[^>]*?href|script[^>]*?src)="([^"]+)"/g)) {
      const url = new URL(value, `${origin}${path}`)
      if (url.origin !== origin) continue
      if (!loaded.has(url.pathname)) {
        const asset = await get(url.pathname)
        expect(asset.status === 200, `${path}: ${url.pathname} answered ${asset.status}`)
        loaded.set(url.pathname, asset.status === 200 && url.pathname.endsWith('.css') ? await checkStylesheet(url, await asset.text()) : [])
      }
      for (const family of loaded.get(url.pathname)) families.add(family)
    }
    pageFonts.set(path, families)
    return html
  }

  const docs = `${base}docs/`
  const deep = `${docs}reference/cli.html`
  expect((await loadPage(docs)).includes('<title>'), `${docs} has no title`)
  const deepHtml = await loadPage(deep)
  expect(deepHtml.includes('furo'), `${deep} does not use the furo theme`)
  // The documentation links back to the project page: from reference/cli.html that is ../../index.html.
  expect(new URL('../../index.html', `${origin}${deep}`).pathname === `${base}index.html` && deepHtml.includes('href="../../index.html"'), `${deep} has no link to the project page`)
  // Both languages: each page links to the same page of the other one, and the Japanese site links back to the project page.
  const docsJa = `${docs}ja/`
  const deepJa = `${docsJa}reference/cli.html`
  expect(/<html[^>]*lang="ja"/.test(await loadPage(docsJa)), `${docsJa} is not the Japanese site`)
  const deepJaHtml = await loadPage(deepJa)
  expect(/<html[^>]*lang="ja"/.test(deepJaHtml) && deepJaHtml.includes('furo'), `${deepJa} is not a Japanese furo page`)
  const target = (html, from, hreflang) => {
    const m = html.match(new RegExp(`href="([^"]+)"[^>]*hreflang="${hreflang}"`))
    return m ? new URL(m[1], `${origin}${from}`).pathname.replace(/index\.html$/, '') : null
  }
  expect(target(deepHtml, deep, 'ja') === deepJa, `${deep} does not link to ${deepJa} (${target(deepHtml, deep, 'ja')})`)
  expect(target(deepJaHtml, deepJa, 'en') === deep, `${deepJa} does not link to ${deep} (${target(deepJaHtml, deepJa, 'en')})`)
  expect(target(await loadPage(docs), docs, 'ja') === docsJa, `${docs} does not link to ${docsJa}`)
  expect(target(await loadPage(docsJa), docsJa, 'en') === docs, `${docsJa} does not link to ${docs}`)
  expect(deepJaHtml.includes('href="../../../index.html"'), `${deepJa} has no link to the project page`)
  // Both documentation sites are set in the site's fonts, whose files the web build serves (web/src/pages/fonts.css.ts).
  for (const page of [docs, deep, docsJa, deepJa]) {
    for (const family of ['BIZ UDPGothic', 'JetBrains Mono']) {
      expect(pageFonts.get(page)?.has(family), `${page} loads no @font-face for ${family}`)
    }
  }
  for (const path of [`${docsJa}search.html`, `${docsJa}searchindex.js`]) {
    expect((await get(path)).status === 200, `${path} is not served`)
  }
  expect((await get(docsJa.slice(0, -1))).headers.get('location') === docsJa, `${docsJa.slice(0, -1)} does not redirect to ${docsJa}`)

  // The top-level READMEs link the documentation at its published address; each such link must name a page of this
  // build, because the published copy is the previous deployment (docs/README.md, "Links from the top-level README").
  const SITE = 'https://iamtatsuki05.github.io/jabara/'
  const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..')
  let readmeLinks = 0
  for (const name of ['README.md', 'README_JA.md']) {
    for (const [, target] of readFileSync(join(repoRoot, name), 'utf8').matchAll(/\]\(([^)\s]+)\)/g)) {
      const link = target.split('#')[0]
      if (!link.startsWith(`${SITE}docs/`)) continue
      readmeLinks++
      expect((await get(`${base}${link.slice(SITE.length)}`)).status === 200, `${name} links ${link}, which the site does not serve`)
    }
  }
  expect(readmeLinks >= 20, `only ${readmeLinks} documentation links found in the READMEs`)

  for (const path of [base, `${base}demo/`, `${base}results/`, `${docs}search.html`, `${docs}genindex.html`, `${docs}_static/documentation_options.js`, `${docs}_static/searchtools.js`, `${docs}searchindex.js`, `${docs}objects.inv`]) {
    expect((await get(path)).status === 200, `${path} is not served`)
  }
  const index = await (await get(`${docs}searchindex.js`)).text()
  expect(index.startsWith('Search.setIndex('), `${docs}searchindex.js is not a search index`)

  const redirected = await get(docs.slice(0, -1))
  expect(redirected.status === 301 && redirected.headers.get('location') === docs, `${docs.slice(0, -1)} does not redirect to ${docs}`)
  expect((await get('/docs/')).status === 404, '/docs/ outside the base is served')
  expect((await get(`${base}docs/_sources/index.md.txt`)).status === 200, 'docs/_sources is not served')
  expect((await get(`${docs}.doctrees/`)).status === 404, 'docs/.doctrees is in the artifact')
  expect((await get(`${docs}.buildinfo`)).status === 404, 'docs/.buildinfo is in the artifact')
  console.log(`${readmeLinks} README links served; ${loaded.size} stylesheets and scripts and ${fontFiles.size} files they name served with 200 across the documentation pages`)
} finally {
  server.kill()
}
if (problems.length) {
  console.error(problems.join('\n'))
  process.exit(1)
}
console.log(`site under ${base} OK`)
