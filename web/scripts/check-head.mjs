// Check the head of every built page: its title, description, icons, manifest, theme colours, canonical URL, the
// Open Graph and Twitter tags, the feed and sitemap links, and the JSON-LD. Every file a page or the manifest names
// must exist under the base path, and each PNG must have the size it claims. The sitemap is the one exception: the
// assembly writes it (scripts/assemble-site.mjs), and check-surfaces.mjs checks it there. Each page must also have one
// main landmark, one h1, the site header, navigation and footer, headings that skip no level, and a space between a
// word and a link or code that follows it.
// Usage: node scripts/check-head.mjs <dir> </base/>
import { existsSync, readFileSync, statSync } from 'node:fs'
import { join, resolve } from 'node:path'

const SITE = 'https://iamtatsuki05.github.io/jabara/'
const PAGES = { 'index.html': '', 'demo/index.html': 'demo/', 'results/index.html': 'results/', 'about/index.html': 'about/', 'updates/index.html': 'updates/', '404.html': null }

const [dir, base] = process.argv.slice(2)
if (!dir || !base?.startsWith('/') || !base.endsWith('/')) {
  console.error('usage: check-head.mjs <dir> </base/>')
  process.exit(2)
}
const root = resolve(dir)
const problems = []
let checked = 0

/** The attributes of every tag `name` in `html`, as objects. */
const tags = (html, name) =>
  [...html.matchAll(new RegExp(`<${name}\\b([^>]*)>`, 'g'))].map(([, attrs]) =>
    Object.fromEntries([...attrs.matchAll(/([\w:-]+)="([^"]*)"/g)].map(([, k, v]) => [k, v])),
  )

/** The width and height of a PNG, from its IHDR chunk. */
const pngSize = (file) => {
  const b = readFileSync(file)
  return b.toString('latin1', 1, 4) === 'PNG' ? [b.readUInt32BE(16), b.readUInt32BE(20)] : null
}

/** The file under `root` that a URL names, for a URL under the base or under the published site. */
const local = (url) => {
  const path = url.startsWith(SITE) ? url.slice(SITE.length) : url.startsWith(base) ? url.slice(base.length) : null
  return path === null ? null : join(root, path)
}

const expectFile = (page, what, url, size) => {
  checked++
  const file = local(url)
  if (!file) return problems.push(`${page}: ${what} ${url} is outside ${base} and ${SITE}`)
  if (!existsSync(file) || (statSync(file).isDirectory() && !existsSync(join(file, 'index.html')))) return problems.push(`${page}: ${what} ${url} has no file`)
  if (size) {
    const got = pngSize(file)
    if (!got || got[0] !== size[0] || got[1] !== size[1]) problems.push(`${page}: ${what} ${url} is ${got?.join('x')}, not ${size.join('x')}`)
  }
}

for (const [page, path] of Object.entries(PAGES)) {
  const html = readFileSync(join(root, page), 'utf8')
  const meta = (key, value) => tags(html, 'meta').filter((m) => m[key] === value)
  const content = (key, value) => meta(key, value)[0]?.content
  const links = (rel) => tags(html, 'link').filter((l) => l.rel === rel)

  const title = html.match(/<title>([^<]+)<\/title>/)?.[1]
  if (!title || !title.includes('Jabara')) problems.push(`${page}: the title does not name Jabara (${title})`)
  if ((content('name', 'description') ?? '').length < 40) problems.push(`${page}: no description of a sentence`)
  const themes = meta('name', 'theme-color')
  if (!themes.some((m) => m.media?.includes('light')) || !themes.some((m) => m.media?.includes('dark'))) {
    problems.push(`${page}: theme-color is not set for both light and dark`)
  }

  const svg = links('icon').find((l) => l.type === 'image/svg+xml')
  const png = links('icon').find((l) => l.type === 'image/png')
  const touch = links('apple-touch-icon')[0]
  const manifest = links('manifest')[0]
  if (!svg || !png || !touch || !manifest) problems.push(`${page}: an icon, the apple-touch-icon or the manifest is missing`)
  if (svg) expectFile(page, 'icon', svg.href)
  if (png) expectFile(page, 'icon', png.href, png.sizes?.split('x').map(Number))
  if (touch) expectFile(page, 'apple-touch-icon', touch.href, [180, 180])
  if (manifest) expectFile(page, 'manifest', manifest.href)

  const canonical = links('canonical')[0]?.href
  if (path === null) {
    if (canonical) problems.push(`${page}: the 404 page names a canonical URL`)
    if (!content('name', 'robots')?.includes('noindex')) problems.push(`${page}: the 404 page is not marked noindex`)
  } else {
    if (canonical !== SITE + path) problems.push(`${page}: canonical is ${canonical}, not ${SITE + path}`)
    if (content('property', 'og:url') !== SITE + path) problems.push(`${page}: og:url is not ${SITE + path}`)
  }
  for (const key of ['og:title', 'og:description', 'og:image', 'og:image:alt', 'og:type', 'og:site_name']) {
    if (!content('property', key)) problems.push(`${page}: no ${key}`)
  }
  for (const key of ['twitter:card', 'twitter:title', 'twitter:description', 'twitter:image']) {
    if (!content('name', key)) problems.push(`${page}: no ${key}`)
  }
  if (content('name', 'twitter:card') !== 'summary_large_image') problems.push(`${page}: twitter:card is not summary_large_image`)
  const image = content('property', 'og:image')
  if (image) {
    const size = [Number(content('property', 'og:image:width')), Number(content('property', 'og:image:height'))]
    if (size[0] !== 1200 || size[1] !== 630) problems.push(`${page}: og:image is declared ${size.join('x')}, not 1200x630`)
    expectFile(page, 'og:image', image, [1200, 630])
  }
  if (content('name', 'twitter:image') !== image) problems.push(`${page}: twitter:image differs from og:image`)

  const feed = tags(html, 'link').find((l) => l.rel === 'alternate' && l.type === 'application/rss+xml')
  if (feed) expectFile(page, 'feed', feed.href)
  else problems.push(`${page}: no feed link`)
  if (links('sitemap')[0]?.href !== `${base}sitemap.xml`) problems.push(`${page}: the sitemap link is not ${base}sitemap.xml`)

  const ld = [...html.matchAll(/<script type="application\/ld\+json">([^<]*)<\/script>/g)].map(([, text]) => text)
  if (path === null) {
    if (ld.length) problems.push(`${page}: the 404 page has JSON-LD`)
  } else if (ld.length !== 1) {
    problems.push(`${page}: ${ld.length} JSON-LD blocks, not 1`)
  } else {
    let data
    try {
      data = JSON.parse(ld[0])
    } catch (e) {
      problems.push(`${page}: the JSON-LD does not parse: ${e.message}`)
    }
    if (data) {
      if (data['@context'] !== 'https://schema.org') problems.push(`${page}: the JSON-LD context is not https://schema.org`)
      const nodes = data['@graph'] ?? []
      const self = nodes.find((n) => n['@id'] === SITE + path)
      if (!self || self.url !== SITE + path) problems.push(`${page}: the JSON-LD describes no page at ${SITE + path}`)
      if (!nodes.some((n) => n['@type'] === 'SoftwareSourceCode')) problems.push(`${page}: the JSON-LD has no SoftwareSourceCode`)
      if (path && !nodes.some((n) => n['@type'] === 'BreadcrumbList')) problems.push(`${page}: the JSON-LD has no BreadcrumbList`)
      // Every address of this site in the JSON-LD must be a page of the build; the fragment names a node, not an element.
      const walk = (value) => {
        if (typeof value === 'string') {
          if (value.startsWith(SITE)) expectFile(page, 'JSON-LD URL', value.split('#')[0])
        } else if (value && typeof value === 'object') Object.values(value).forEach(walk)
      }
      walk(data)
    }
  }

  // Landmarks and heading order, from the HTML as served (scripts and noscript fall-backs aside).
  const body = html.replace(/<(script|noscript|template)\b[\s\S]*?<\/\1>/g, '')
  for (const [tag, count] of [['main', 1], ['h1', 1], ['footer class="site-foot"', 1], ['header class="site-head"', 1], ['nav class="site-nav" aria-label="Site"', 1]]) {
    const found = body.split(`<${tag}`).length - 1
    if (found !== count) problems.push(`${page}: ${found} <${tag}>, not ${count}`)
  }
  // Astro drops a line break between a word and an inline tag, so a source line that ends at "the" and a next one that
  // starts with "<a" render as "the<a". Such a join reads as one word.
  for (const [glued] of body.matchAll(/[a-z0-9,]<(?:a |code>|strong>)|<\/(?:a|code|strong)>[A-Za-z]/g)) problems.push(`${page}: no space at ${glued}`)
  // The body of a page opens every link that is not an anchor in a new tab (the 404 page, a dead end, does not), so a
  // reader keeps the page. pages.test.ts checks the rendered pages; this also covers the Updates page.
  if (path !== null) {
    const main = body.match(/<main\b[\s\S]*<\/main>/)?.[0] ?? ''
    for (const [link] of main.matchAll(/<a\b[^>]*>/g)) {
      if (/href="#/.test(link)) continue
      if (!/target="_blank"/.test(link) || !/rel="[^"]*noopener/.test(link) || !/aria-describedby="new-tab-hint"/.test(link)) problems.push(`${page}: ${link} does not open in a new tab`)
    }
  }
  let level = 0
  for (const [, n] of body.matchAll(/<h([1-6])\b/g)) {
    if (Number(n) > level + 1) problems.push(`${page}: an h${n} follows an h${level || 'none'}`)
    level = Number(n)
  }
}

const manifest = JSON.parse(readFileSync(join(root, 'manifest.webmanifest'), 'utf8'))
for (const icon of manifest.icons) {
  // Manifest URLs resolve against the manifest's own address, which sits at the base.
  const size = icon.sizes === 'any' ? null : icon.sizes.split('x').map(Number)
  expectFile('manifest.webmanifest', `icon ${icon.purpose ?? 'any'}`, new URL(icon.src, `http://x${base}`).pathname, size)
}
if (new URL(manifest.start_url, `http://x${base}`).pathname !== base) problems.push(`manifest.webmanifest: start_url does not lead to ${base}`)

console.log(`${Object.keys(PAGES).length} pages, ${checked} head files checked under ${base}`)
if (problems.length) {
  console.error(problems.join('\n'))
  process.exit(1)
}
