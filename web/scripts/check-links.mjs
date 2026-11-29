// Check every internal link and asset in the built pages. A link that resolves outside the base path, or to a
// file that is not in the build, fails the run. External (https) links are listed but not fetched.
// A target under an optional <deferred> prefix (for example docs/) is added to the site later, by assemble-site.mjs:
// it must stay inside the base but is not looked up in <dir>. Run the check again on the assembled site without it.
// Usage: node scripts/check-links.mjs <dir> <base> [<deferred prefix>]
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { join, resolve } from 'node:path'

const [dir, base, deferred] = process.argv.slice(2)
if (!dir || !base?.startsWith('/') || !base.endsWith('/')) {
  console.error('usage: check-links.mjs <dir> </base/> [deferred/]')
  process.exit(2)
}
const root = resolve(dir)
const origin = 'http://site.invalid'
const pages = []
const walk = (d) => {
  for (const name of readdirSync(d)) {
    const p = join(d, name)
    if (statSync(p).isDirectory()) walk(p)
    else if (name.endsWith('.html')) pages.push(p)
  }
}
walk(root)

const problems = []
const external = new Set()
let checked = 0
for (const page of pages) {
  const rel = page.slice(root.length + 1)
  // 404.html is served for any path, so it is judged at an arbitrary depth.
  const pageUrl = rel === '404.html' ? `${origin}${base}no/such/page/` : `${origin}${base}${rel.replace(/index\.html$/, '')}`
  const html = readFileSync(page, 'utf8')
  for (const [, attr, value] of html.matchAll(/\b(href|src)="([^"]*)"/g)) {
    if (value === '' || value.startsWith('data:') || value.startsWith('#') || value.startsWith('mailto:')) continue
    const url = new URL(value, pageUrl)
    if (url.origin !== origin) {
      external.add(url.href)
      continue
    }
    checked++
    if (!url.pathname.startsWith(base)) {
      problems.push(`${rel}: ${attr}="${value}" leaves ${base} (${url.pathname})`)
      continue
    }
    if (deferred && url.pathname.startsWith(`${base}${deferred}`)) continue
    let file = join(root, decodeURIComponent(url.pathname.slice(base.length)))
    if (existsSync(file) && statSync(file).isDirectory()) file = join(file, 'index.html')
    // A 404.html reached from a made-up depth links by absolute path, so its targets are checked the same way.
    if (!existsSync(file)) problems.push(`${rel}: ${attr}="${value}" has no file at ${url.pathname}`)
  }
}
console.log(`${pages.length} pages, ${checked} internal links checked under ${base}`)
for (const u of [...external].sort()) console.log(`external, not fetched: ${u}`)
if (problems.length) {
  console.error(problems.join('\n'))
  process.exit(1)
}
