import { repositoryFile } from './repository'

/** The version of the jabara package, from the [project] table of pyproject.toml, so the pages cannot drift from it. */
const project = repositoryFile('pyproject.toml').split(/^\[/m).find((table) => table.startsWith('project]')) ?? ''
export const VERSION = project.match(/^version = "([^"]+)"$/m)?.[1] ?? fail()

function fail(): never {
  throw new Error('pyproject.toml has no version in [project]')
}
