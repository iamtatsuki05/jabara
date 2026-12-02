import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

/**
 * A file of the repository, read when the site is built. Astro's root is the working directory (web/), and the
 * repository is its parent. Vite refuses to import a file outside its root in the tests and the dev server, and a
 * path relative to this module would not survive bundling, so the file is read by path.
 */
export const repositoryFile = (path: string): string => readFileSync(resolve(process.cwd(), '..', path), 'utf8')

// Throwaway probe for the CI path filter; never merged.
