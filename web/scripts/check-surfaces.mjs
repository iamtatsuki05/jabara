// Check the files that crawlers, feed readers and agents read, in the assembled site: robots.txt, sitemap.xml, rss.xml,
// llms.txt and llms-full.txt. Each must exist and parse, and every URL of the site that it names must resolve to a
// file of the assembled site (a fragment to an element with that id).
// Usage: node scripts/check-surfaces.mjs <dir>
import { existsSync, readFileSync, statSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { JSDOM } from 'jsdom'

const SITE = 'https://iamtatsuki05.github.io/jabara/'
const PAGES = ['', 'demo/', 'results/', 'about/', 'updates/', 'docs/', 'docs/ja/']

const dir = process.argv[2]
if (!dir) {
  console.error('usage: check-surfaces.mjs <dir>')
  process.exit(2)
}
const root = resolve(dir)
const problems = []
let checked = 0

const read = (name) => {
  if (!existsSync(join(root, name))) {
    problems.push(`${name} is missing`)
    return null
  }
  return readFileSync(join(root, name), 'utf8')
}

/** The document of an XML file, or null after a problem when it does not parse. */
const xml = (name) => {
  const text = read(name)
  if (text === null) return null
  try {
    return new JSDOM(text, { contentType: 'application/xml' }).window.document
  } catch (e) {
    problems.push(`${name} is not well-formed XML: ${e.message}`)
    return null
  }
}

/** Check that a URL of the published site names a file of the assembled site, and its fragment an id in that file. */
const resolves = (where, url) => {
  checked++
  if (!url.startsWith(SITE)) return problems.push(`${where}: ${url} is not under ${SITE}`)
  const [path, fragment] = url.slice(SITE.length).split('#')
  let file = join(root, decodeURIComponent(path))
  if (existsSync(file) && statSync(file).isDirectory()) file = join(file, 'index.html')
  if (!existsSync(file)) return problems.push(`${where}: ${url} has no file`)
  if (fragment && !readFileSync(file, 'utf8').includes(`id="${fragment}"`)) problems.push(`${where}: ${url} names no element of ${path || 'index.html'}`)
}

const robots = read('robots.txt')
if (robots !== null && !robots.split('\n').includes(`Sitemap: ${SITE}sitemap.xml`)) problems.push(`robots.txt does not name ${SITE}sitemap.xml`)

const sitemap = xml('sitemap.xml')
const listed = []
if (sitemap) {
  if (sitemap.documentElement.localName !== 'urlset' || sitemap.documentElement.namespaceURI !== 'http://www.sitemaps.org/schemas/sitemap/0.9') {
    problems.push('sitemap.xml is not a sitemaps.org urlset')
  }
  for (const url of sitemap.getElementsByTagName('url')) {
    const loc = url.getElementsByTagName('loc')[0]?.textContent ?? ''
    resolves('sitemap.xml', loc)
    listed.push(loc)
  }
  if (new Set(listed).size !== listed.length) problems.push('sitemap.xml lists a page twice')
  for (const page of PAGES) if (!listed.includes(SITE + page)) problems.push(`sitemap.xml does not list ${SITE + page}`)
  for (const loc of listed) if (/(^|\/)(404|search|genindex)\.html$/.test(loc)) problems.push(`sitemap.xml lists ${loc}`)
}

const feed = xml('rss.xml')
if (feed) {
  const channel = feed.querySelector('rss[version="2.0"] > channel')
  if (!channel) problems.push('rss.xml has no RSS 2.0 channel')
  const text = (node, name) => node.getElementsByTagName(name)[0]?.textContent?.trim() ?? ''
  if (channel && (!text(channel, 'title') || !text(channel, 'description'))) problems.push('rss.xml: the channel has no title or description')
  if (channel) resolves('rss.xml channel', text(channel, 'link'))
  const self = feed.getElementsByTagNameNS('http://www.w3.org/2005/Atom', 'link')[0]
  if (self?.getAttribute('href') !== `${SITE}rss.xml` || self?.getAttribute('rel') !== 'self') problems.push('rss.xml has no atom:link to itself')
  const items = [...feed.getElementsByTagName('item')]
  if (items.length === 0) problems.push('rss.xml has no item')
  let previous = Infinity
  for (const item of items) {
    const title = text(item, 'title')
    const date = Date.parse(text(item, 'pubDate'))
    if (!title || !text(item, 'description') || Number.isNaN(date)) problems.push(`rss.xml: the item "${title}" lacks a title, a description or a date`)
    if (date > previous) problems.push(`rss.xml: the item "${title}" is out of date order`)
    previous = date
    resolves(`rss.xml item "${title}"`, text(item, 'link'))
    if (text(item, 'guid') !== text(item, 'link')) problems.push(`rss.xml: the guid of "${title}" is not its link`)
  }
}

// llms.txt (https://llmstxt.org): an h1, a blockquote summary, then sections of links.
const llms = read('llms.txt')
if (llms !== null) {
  const lines = llms.split('\n')
  if (lines[0] !== '# Jabara') problems.push('llms.txt does not start with "# Jabara"')
  const summary = lines.findIndex((line) => line.startsWith('> '))
  const section = lines.findIndex((line) => line.startsWith('## '))
  if (summary < 0 || section < 0 || summary > section) problems.push('llms.txt has no summary before its sections')
  const linked = [...llms.matchAll(/\]\((https:[^)\s]+)\)/g)].map(([, url]) => url)
  for (const url of new Set([...linked, ...[...llms.matchAll(/https:\/\/\S+/g)].map(([u]) => u.replace(/[).,:]+$/, ''))])) {
    if (url.startsWith(SITE)) resolves('llms.txt', url)
  }
  // Every page of the English documentation is described in llms.txt, so a new page cannot go unlisted.
  for (const loc of listed) {
    if (loc.startsWith(`${SITE}docs/`) && !loc.startsWith(`${SITE}docs/ja/`) && loc !== `${SITE}docs/` && !linked.includes(loc)) problems.push(`llms.txt does not link ${loc}`)
  }
}

const full = read('llms-full.txt')
if (full !== null) {
  if (!full.startsWith('# ')) problems.push('llms-full.txt does not start with a heading')
  const sources = [...full.matchAll(/^Source: (\S+)$/gm)].map(([, url]) => url)
  if (sources.length < 10) problems.push(`llms-full.txt has ${sources.length} pages`)
  for (const url of sources) resolves('llms-full.txt', url)
  if (/^```\{(include|literalinclude|toctree)\}/m.test(full)) problems.push('llms-full.txt still holds an include or a toctree')
}

console.log(`${listed.length} pages in sitemap.xml; ${checked} URLs of robots.txt, sitemap.xml, rss.xml, llms.txt and llms-full.txt checked`)
if (problems.length) {
  console.error(problems.join('\n'))
  process.exit(1)
}
