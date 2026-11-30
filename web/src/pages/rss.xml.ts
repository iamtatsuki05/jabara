import rss from '@astrojs/rss'
import { SITE } from '../structured-data'
import { updates } from '../updates'

export async function GET(): Promise<Response> {
  return rss({
    title: 'Jabara updates',
    description: 'What changed in Jabara, a Python library that compresses the weights and optimizer state of training checkpoints.',
    site: SITE,
    xmlns: { atom: 'http://www.w3.org/2005/Atom' },
    customData: `<language>en</language><atom:link href="${SITE}rss.xml" rel="self" type="application/rss+xml"/>`,
    items: (await updates()).map((entry) => ({
      title: entry.data.title,
      link: `${SITE}updates/#${entry.id}`,
      pubDate: entry.data.date,
      description: entry.rendered!.html,
    })),
  })
}
