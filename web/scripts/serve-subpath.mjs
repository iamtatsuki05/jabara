// Serve a built site under a sub-path and answer 404 for everything else, as a GitHub Pages project site does.
// Usage: node scripts/serve-subpath.mjs <dir> <base> <port>
import { createReadStream, existsSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { extname, join, normalize, resolve } from 'node:path'

const [dir, base, port] = process.argv.slice(2)
if (!dir || !base?.startsWith('/') || !base.endsWith('/') || !port) {
  console.error('usage: serve-subpath.mjs <dir> </base/> <port>')
  process.exit(2)
}
const root = resolve(dir)
const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8', '.whl': 'application/octet-stream', '.jabara': 'application/octet-stream' }

function send404(res) {
  const page = join(root, '404.html')
  res.writeHead(404, { 'content-type': types['.html'] })
  if (existsSync(page)) createReadStream(page).pipe(res)
  else res.end('not found')
}

createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname)
  if (!path.startsWith(base)) return send404(res)
  let file = normalize(join(root, path.slice(base.length)))
  if (!file.startsWith(root)) return send404(res)
  if (existsSync(file) && statSync(file).isDirectory()) file = join(file, 'index.html')
  if (!existsSync(file)) return send404(res)
  res.writeHead(200, { 'content-type': types[extname(file)] ?? 'application/octet-stream' })
  createReadStream(file).pipe(res)
}).listen(Number(port), '127.0.0.1')
