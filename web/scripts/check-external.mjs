// Check that the external links of the site's own pages (the repository, its files and issues, and the pull requests
// that the updates name) are not dead.
// A link fails the check when the server says the page is gone (404 or 410). A server error, a rate limit, or a
// timeout after the retries is reported as a warning: it says nothing about the link.
// Offline, the check is skipped; in CI (CI=true) an unreachable network fails it, so the check cannot silently not run.
// Usage: node scripts/check-external.mjs <dir>
import { readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

const dir = process.argv[2]
if (!dir) {
  console.error('usage: check-external.mjs <dir>')
  process.exit(2)
}
const root = resolve(dir)
// The project pages and the 404 page only; the documentation is a generated site with its own external links.
const pages = ['index.html', '404.html', 'demo/index.html', 'results/index.html', 'about/index.html', 'updates/index.html']
// The site's own published addresses (canonical URLs) are left out: the published copy is the previous deployment, so a
// new page answers 404 there until this build deploys. check-links.mjs checks them against the build.
const SITE = 'https://iamtatsuki05.github.io/jabara/'
const links = new Set()
for (const page of pages) {
  for (const [, url] of readFileSync(join(root, page), 'utf8').matchAll(/\bhref="(https:\/\/[^"]+)"/g)) if (!url.startsWith(SITE)) links.add(url)
}
const fetchStatus = async (url) => {
  const res = await fetch(url, { redirect: 'follow', signal: AbortSignal.timeout(20_000) })
  return res.status
}

try {
  await fetchStatus('https://github.com/')
} catch (e) {
  if (process.env.CI) {
    console.error(`the network is unreachable in CI: ${e.message}`)
    process.exit(1)
  }
  console.log(`skipped: no network (${e.message})`)
  process.exit(0)
}
const problems = []
for (const url of [...links].sort()) {
  let status
  for (let attempt = 0; attempt < 4 && status !== 200; attempt++) {
    // GitHub answers 503 now and then; back off before asking again.
    if (attempt) await new Promise((r) => setTimeout(r, 2000 * attempt))
    try {
      status = await fetchStatus(url)
    } catch (e) {
      status = e.message
    }
  }
  console.log(`${status} ${url}`)
  if (status === 404 || status === 410) problems.push(`${url} answered ${status}`)
  else if (status !== 200) console.log(`::warning::${url} could not be verified: it answered ${status} after 4 tries`)
}
if (!links.size) problems.push('no external links found; the check looks at the wrong files')
if (problems.length) {
  console.error(problems.join('\n'))
  process.exit(1)
}
