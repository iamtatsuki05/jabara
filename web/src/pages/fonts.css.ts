// The site's font faces at an address that does not change, for the documentation (docs/_templates/base.html links
// it). Vite rewrites the package's url()s to the hashed files that the site's own stylesheet names, so the two share
// every download.
import text400 from '@fontsource/biz-udpgothic/400.css?inline'
import text700 from '@fontsource/biz-udpgothic/700.css?inline'

const code = `@font-face {
  font-family: 'JetBrains Mono';
  src: url('${import.meta.env.BASE_URL.replace(/\/?$/, '/')}fonts/jetbrains-mono.woff2') format('woff2');
  font-weight: 100 800;
  font-display: swap;
}
`

export function GET(): Response {
  return new Response(`${text400}\n${text700}\n${code}`, { headers: { 'Content-Type': 'text/css; charset=utf-8' } })
}
