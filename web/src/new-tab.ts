import { iconMarkup } from './icons'

/**
 * Mark the links of HTML that Markdown wrote (an Updates entry) as NewTabLink.astro writes its link: a new tab, the
 * external icon, and Base.astro's #new-tab-hint as the description. Markdown gives no place for the component.
 */
export function markNewTab(html: string): string {
  return html.replace(
    /<a href="(https?:[^"]*)">([\s\S]*?)<\/a>/g,
    (_, href: string, text: string) => `<a href="${href}" target="_blank" rel="noopener" aria-describedby="new-tab-hint">${text}${iconMarkup('external')}</a>`,
  )
}
