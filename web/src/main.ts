import { CODECS } from './codecs.generated'
import { INSTALL_COMMAND } from './site'
import { SNIPPETS } from './snippets.generated'

function setText(id: string, text: string): void {
  const node = document.getElementById(id)
  if (!node) throw new Error(`missing element #${id}`)
  node.textContent = text
}

setText('install', INSTALL_COMMAND)
for (const [key, code] of Object.entries(SNIPPETS)) setText(`sample-${key}`, code)

const body = document.querySelector<HTMLTableSectionElement>('#codecs tbody')!
for (const codec of CODECS) {
  const row = body.insertRow()
  const name = document.createElement('th')
  name.scope = 'row'
  const code = document.createElement('code')
  code.textContent = codec.id
  name.append(code)
  row.append(name)
  row.insertCell().textContent = codec.lossless ? 'lossless' : 'lossy'
  row.insertCell().textContent = codec.needsBase ? 'yes' : 'no'
}
