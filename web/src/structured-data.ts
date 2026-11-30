/** The schema.org description of a page, embedded in its head as JSON-LD for search engines and agents. */

export const SITE = 'https://iamtatsuki05.github.io/jabara/'
const REPO = 'https://github.com/iamtatsuki05/jabara'

/** Every page with an address other than the project page, with its name in the breadcrumb and its schema.org type. */
const PAGES: Record<string, { name: string; type: string }> = {
  'demo/': { name: 'Demo', type: 'WebPage' },
  'results/': { name: 'Results', type: 'WebPage' },
  'about/': { name: 'About', type: 'AboutPage' },
  'updates/': { name: 'Updates', type: 'CollectionPage' },
}

const website = { '@type': 'WebSite', '@id': `${SITE}#website`, url: SITE, name: 'Jabara', inLanguage: 'en' }

const software = {
  '@type': 'SoftwareSourceCode',
  '@id': `${SITE}#software`,
  name: 'Jabara',
  description:
    'A Python library that compresses the model weights and optimizer state of training checkpoints behind one codec interface, lossless by default.',
  url: SITE,
  codeRepository: REPO,
  programmingLanguage: 'Python',
  runtimePlatform: 'Python 3.10 or newer',
  license: 'https://spdx.org/licenses/MIT.html',
  author: { '@type': 'Person', name: 'Tatsuki Okada', url: 'https://github.com/iamtatsuki05' },
}

/**
 * The JSON-LD of the page at `path` ('' for the project page), as text that is safe inside a script element. A path
 * not listed in PAGES throws, so that a new page cannot ship without its breadcrumb name.
 */
export function structuredData(path: string, title: string, description: string): string {
  const page = path === '' ? { name: 'Jabara', type: 'WebPage' } : PAGES[path]
  if (!page) throw new Error(`structured-data.ts has no entry for the page ${path}`)
  const url = SITE + path
  const graph: object[] = [
    website,
    software,
    {
      '@type': page.type,
      '@id': url,
      url,
      name: title,
      description,
      isPartOf: { '@id': website['@id'] },
      about: { '@id': software['@id'] },
      ...(path && { breadcrumb: { '@id': `${url}#breadcrumb` } }),
    },
  ]
  if (path) {
    graph.push({
      '@type': 'BreadcrumbList',
      '@id': `${url}#breadcrumb`,
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: 'Jabara', item: SITE },
        { '@type': 'ListItem', position: 2, name: page.name, item: url },
      ],
    })
  }
  // A "</script>" inside a string would end the element early; \u003c reads back as the same JSON.
  return JSON.stringify({ '@context': 'https://schema.org', '@graph': graph }).replaceAll('<', '\\u003c')
}
