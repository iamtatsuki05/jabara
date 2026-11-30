import { getCollection } from 'astro:content'
import type { Update } from './content.config'

/** The entries of the Updates page, newest first. */
export async function updates(): Promise<Update[]> {
  const entries: Update[] = await getCollection('updates')
  return entries.sort((a, b) => b.data.date.getTime() - a.data.date.getTime())
}

/** The date of an entry as the page shows it, in UTC like the merge time it records: "28 November 2026". */
export const shownDate = (date: Date): string => date.toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' })
