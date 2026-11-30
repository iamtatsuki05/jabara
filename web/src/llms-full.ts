import { posix } from 'node:path'

/**
 * llms-full.txt: the English documentation as one Markdown text, built from the sources in docs/ in the order of the
 * toctrees in docs/index.md. `readFile` gives the text of a repository path ('docs/index.md'). The {include} and
 * {literalinclude} directives are replaced by the files they name, so the generated CLI and codec references and the
 * example scripts are in the text. Any other directive stays as MyST wrote it.
 */
export function llmsFull(readFile: (path: string) => string, site: string): string {
  const read = (path: string): string => {
    try {
      return readFile(path)
    } catch (e) {
      throw new Error(`llms-full.txt needs ${path}: ${(e as Error).message}`)
    }
  }
  const index = read('docs/index.md')
  const pages = [...index.matchAll(/^```\{toctree\}\n([\s\S]*?)^```$/gm)].flatMap(([, body]) =>
    body.split('\n').filter((line) => line.trim() && !line.startsWith(':')),
  )
  if (pages.length === 0) throw new Error('docs/index.md has no toctree entries')
  const sections = ['index', ...pages].map((page) => {
    const path = `docs/${page}.md`
    const url = `${site}docs/${page === 'index' ? '' : `${page}.html`}`
    return `Source: ${url}\n\n${expand(read(path), path, read).trim()}`
  })
  const header = [
    '# Jabara documentation',
    '',
    `> The English documentation of Jabara (${site}docs/), one page after another, generated from the Markdown sources in docs/ of https://github.com/iamtatsuki05/jabara.`,
    '',
    'Blocks such as ```{testcode} and ```{testoutput} are MyST directives: example code and the output that a test checks.',
    `The Python API reference is generated from docstrings and is not in this file: read it at ${site}docs/reference/api.html.`,
  ].join('\n')
  return `${header}\n\n---\n\n${sections.join('\n\n---\n\n')}\n`
}

function expand(text: string, path: string, read: (path: string) => string): string {
  return text
    .replace(/^```\{toctree\}\n[\s\S]*?^```\n?/gm, '')
    .replace(/^```\{(include|literalinclude)\} (\S+)\n((?::[\w-]+:.*\n)*)```$/gm, (_, directive: string, target: string, options: string) => {
      const file = posix.normalize(posix.join(posix.dirname(path), target))
      const language = options.match(/^:language: (\S+)$/m)?.[1]
      const others = options.split('\n').filter((line) => line && !line.startsWith(':language:'))
      if (others.length || (directive === 'include' && language)) throw new Error(`${path}: llms-full.txt cannot apply ${options.trim()} to ${target}`)
      return directive === 'include' ? read(file).trim() : `\`\`\`${language ?? ''}\n${read(file).trimEnd()}\n\`\`\``
    })
}
