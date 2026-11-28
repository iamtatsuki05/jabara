// Build the library wheel with uv and copy it into the site output next to the demo page. The wheel is not committed.
// The demo page reads wheel.json to learn the file name, which carries the version.
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const web = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const target = resolve(web, process.argv[2] ?? 'dist/demo')
const tmp = mkdtempSync(join(tmpdir(), 'jabara-wheel-'))
try {
  execFileSync('uv', ['build', '--wheel', '--out-dir', tmp], { cwd: resolve(web, '..'), stdio: 'inherit' })
  const wheels = readdirSync(tmp).filter((f) => f.endsWith('.whl'))
  if (wheels.length !== 1) throw new Error(`expected one wheel, found ${wheels.length}`)
  mkdirSync(target, { recursive: true })
  copyFileSync(join(tmp, wheels[0]), join(target, wheels[0]))
  writeFileSync(join(target, 'wheel.json'), JSON.stringify({ file: wheels[0] }) + '\n')
  console.log(`wheel: ${join(target, wheels[0])}`)
} finally {
  rmSync(tmp, { recursive: true, force: true })
}
