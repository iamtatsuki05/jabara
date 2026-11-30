// Serve a built site under <base> (/ for the deployed site) and answer 404 for everything else, with 404.html, as GitHub
// Pages does.
// Usage: node scripts/serve-site.mjs <dir> <base> <port>
import { createReadStream, existsSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { extname, join, normalize, resolve } from 'node:path'

const [dir, base, port] = process.argv.slice(2)
if (!dir || !base?.startsWith('/') || !base.endsWith('/') || !port) {
  console.error('usage: serve-site.mjs <dir> </base/> <port>')
  process.exit(2)
}
const root = resolve(dir)
const types = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
  '.txt': 'text/plain; charset=utf-8',
  '.whl': 'application/octet-stream',
}

function send404(res) {
  const page = join(root, '404.html')
  res.writeHead(404, { 'content-type': types['.html'] })
  if (existsSync(page)) createReadStream(page).pipe(res)
  else res.end('not found')
}

function redirect(res, location) {
  res.writeHead(301, { location })
  res.end()
}

createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname)
  // Pages answers a directory without its trailing slash with a 301, so relative links then resolve from the directory.
  if (path === base.slice(0, -1)) return redirect(res, base)
  if (!path.startsWith(base)) return send404(res)
  let file = normalize(join(root, path.slice(base.length)))
  if (!file.startsWith(root)) return send404(res)
  if (existsSync(file) && statSync(file).isDirectory()) {
    if (!path.endsWith('/')) return redirect(res, `${path}/`)
    file = join(file, 'index.html')
  }
  if (!existsSync(file)) return send404(res)
  res.writeHead(200, { 'content-type': types[extname(file)] ?? 'application/octet-stream' })
  createReadStream(file).pipe(res)
}).listen(Number(port), '127.0.0.1')
