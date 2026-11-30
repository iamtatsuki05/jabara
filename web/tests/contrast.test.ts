import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { contrast, declarations, PAIRS, token, type Theme } from './contrast'

const css = readFileSync(resolve(import.meta.dirname, '..', 'src/style.css'), 'utf8')
const tokens = declarations(css)

describe.each(['light', 'dark'] as Theme[])('the %s theme', (theme) => {
  it.each(PAIRS.map(([fg, bg, min]) => ({ fg, bg, min, ratio: contrast(token(tokens, fg, theme), token(tokens, bg, theme)) })))(
    '--$fg on --$bg: $ratio (at least $min)',
    ({ ratio, min }) => {
      expect(ratio).toBeGreaterThanOrEqual(min)
    },
  )
})
