import { llmsFull } from '../llms-full'
import { repositoryFile } from '../repository'
import { SITE } from '../structured-data'

export function GET(): Response {
  return new Response(llmsFull(repositoryFile, SITE), { headers: { 'Content-Type': 'text/plain; charset=utf-8' } })
}
