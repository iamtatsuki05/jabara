// Assemble the published site: the built web pages at the root and the Sphinx html under docs/, where the
// top-level README expects it (docs/README.md, "Links from the top-level README").
// Usage: node scripts/assemble-site.mjs <web-dist> <docs-html> <out>
import { cpSync, existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { basename, join, resolve } from 'node:path'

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
console.log(`assembled ${out}`)
