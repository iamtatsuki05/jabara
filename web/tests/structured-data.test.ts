import { describe, expect, it } from 'vitest'
import { SITE, structuredData } from '../src/structured-data'

describe('structuredData', () => {
  it('describes a page as part of the site, about the software, with a breadcrumb from the project page', () => {
    const { '@context': context, '@graph': graph } = JSON.parse(structuredData('about/', 'About Jabara', 'What Jabara is.'))
    expect(context).toBe('https://schema.org')
    const page = graph.find((n: { '@id': string }) => n['@id'] === `${SITE}about/`)
    expect(page).toMatchObject({ '@type': 'AboutPage', url: `${SITE}about/`, name: 'About Jabara', isPartOf: { '@id': `${SITE}#website` } })
    expect(graph.find((n: { '@type': string }) => n['@type'] === 'SoftwareSourceCode')).toMatchObject({ codeRepository: 'https://github.com/iamtatsuki05/jabara' })
    const crumbs = graph.find((n: { '@type': string }) => n['@type'] === 'BreadcrumbList').itemListElement
    expect(crumbs.map((c: { name: string; item: string }) => [c.name, c.item])).toEqual([['Jabara', SITE], ['About', `${SITE}about/`]])
  })

  it('gives the project page no breadcrumb', () => {
    const { '@graph': graph } = JSON.parse(structuredData('', 'Jabara', 'The project page.'))
    expect(graph.some((n: { '@type': string }) => n['@type'] === 'BreadcrumbList')).toBe(false)
  })

  it('cannot close its script element early', () => {
    const text = structuredData('demo/', 'a </script><b>', 'x')
    expect(text).not.toContain('<')
    expect(JSON.parse(text)['@graph'][2].name).toBe('a </script><b>')
  })

  it('refuses a page it has no breadcrumb name for', () => {
    expect(() => structuredData('nowhere/', 't', 'd')).toThrow('nowhere/')
  })
})
