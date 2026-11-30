/**
 * The Shiki theme of the site's code blocks. Every colour is a token of src/style.css, so the highlighted HTML is
 * written once at build time, follows the light and the dark theme, and is covered by the contrast test.
 */
const color = (token: string) => ({ foreground: `var(--${token})` })

export const codeTheme = {
  name: 'jabara',
  type: 'dark',
  colors: { 'editor.background': 'var(--code-bg)', 'editor.foreground': 'var(--code-ink)' },
  tokenColors: [
    { scope: ['comment', 'punctuation.definition.comment'], settings: color('syntax-comment') },
    { scope: ['keyword.control', 'keyword.operator.logical', 'keyword.operator.word', 'storage.type', 'storage.modifier'], settings: color('syntax-keyword') },
    { scope: ['string', 'punctuation.definition.string'], settings: color('syntax-string') },
    // A shell command's arguments are words, not quoted strings: they stay in the text colour.
    { scope: ['string.unquoted.argument.shell'], settings: color('code-ink') },
    { scope: ['constant.numeric', 'constant.language', 'constant.character'], settings: color('syntax-constant') },
    {
      scope: ['entity.name.function', 'meta.function-call.generic', 'support.function', 'entity.name.command'],
      settings: color('syntax-function'),
    },
    { scope: ['entity.name.type', 'entity.other.inherited-class', 'support.type'], settings: color('syntax-type') },
  ],
}

/** The languages of the site's code blocks, with the name the head of a block shows. */
export const LANGUAGES = { bibtex: 'BibTeX', python: 'Python', shell: 'Shell' } as const
export type Language = keyof typeof LANGUAGES
