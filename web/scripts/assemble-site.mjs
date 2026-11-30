// Assemble the published site: the built web pages at the root and the Sphinx html under docs/, where the
// top-level README expects it (docs/README.md, "Links from the top-level README"), and the sitemap of both.
// Usage: node scripts/assemble-site.mjs <web-dist> <docs-html> <out>
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { basename, join, resolve, sep } from 'node:path'

/** Where the site is published. The sitemap names its pages there, whatever base the build used. */
const SITE = 'https://iamtatsuki05.github.io/jabara/'

const [webDir, docsDir, out] = process.argv.slice(2).map((p) => p && resolve(p))
if (!webDir || !docsDir || !out) {
  console.error('usage: assemble-site.mjs <web-dist> <docs-html> <out>')
  process.exit(2)
}
for (const [what, dir, marker] of [['web build', webDir, 'index.html'], ['docs build', docsDir, 'index.html']]) {
  if (!existsSync(join(dir, marker))) {
    console.error(`${what} not found: no ${join(dir, marker)}`)
    process.exit(1)
  }
}
rmSync(out, { recursive: true, force: true })
mkdirSync(out, { recursive: true })
cpSync(webDir, out, { recursive: true })
// Sphinx leaves .doctrees (pickles) and .buildinfo next to the pages, and furo ships source maps; none belongs on the site.
cpSync(docsDir, join(out, 'docs'), {
  recursive: true,
  filter: (src) => !basename(src).startsWith('.') && !src.endsWith('.map'),
})
// Directories that begin with an underscore (docs/_static, docs/_sources, docs/_modules) must be served as they are.
writeFileSync(join(out, '.nojekyll'), '')

// The sitemap is written here, not by the web build, because only the assembled site holds the documentation pages.
// It lists every page but the 404 page, the pages marked noindex (Sphinx's search page), Sphinx's generated indexes,
// and anything under a directory that begins with an underscore (static files, sources, highlighted modules).
const pages = readdirSync(out, { recursive: true })
  .map((file) => file.split(sep).join('/'))
  .filter((file) => file.endsWith('.html') && file !== '404.html' && !/(^|\/)_/.test(file) && !/(^|\/)(genindex|py-modindex)\.html$/.test(file))
  .filter((file) => !/<meta name="robots" content="[^"]*noindex/.test(readFileSync(join(out, file), 'utf8')))
  .map((file) => SITE + file.replace(/(^|\/)index\.html$/, '$1'))
  .sort()
writeFileSync(
  join(out, 'sitemap.xml'),
  `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${pages.map((url) => `  <url><loc>${url}</loc></url>\n`).join('')}</urlset>\n`,
)
console.log(`sitemap.xml lists ${pages.length} pages`)
console.log(`assembled ${out}`)
