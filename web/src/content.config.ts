import { defineCollection } from 'astro:content'
import { glob } from 'astro/loaders'
import { z } from 'astro/zod'

/**
 * One entry of the Updates page and the feed. `date` is when the last pull request of the entry merged, in UTC; the
 * body names those pull requests.
 */
export const updateSchema = z.object({
  title: z.string().min(1),
  date: z.coerce.date(),
})

export type Update = { id: string; data: z.infer<typeof updateSchema>; rendered?: { html: string } }

export const collections = {
  updates: defineCollection({ loader: glob({ pattern: '*.md', base: './src/content/updates' }), schema: updateSchema }),
}
