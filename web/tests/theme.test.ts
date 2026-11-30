import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const script = readFileSync(resolve(import.meta.dirname, '..', 'src/theme-init.js'), 'utf8')
const root = document.documentElement

/** Run the head script as a page would, then finish parsing the page. */
function load(): void {
  new Function(script)()
  document.dispatchEvent(new Event('DOMContentLoaded'))
}

const media = () => [...document.querySelectorAll('meta[name="theme-color"]')].map((m) => m.getAttribute('media'))
const checked = () => document.querySelector<HTMLInputElement>('input[name="theme"]:checked')!.value
function choose(value: string): void {
  const input = document.querySelector<HTMLInputElement>(`input[name="theme"][value="${value}"]`)!
  input.checked = true
  input.dispatchEvent(new Event('change', { bubbles: true }))
}

beforeEach(() => {
  localStorage.clear()
  root.removeAttribute('data-theme')
  root.removeAttribute('data-js')
  document.head.innerHTML = `
    <meta name="theme-color" media="(prefers-color-scheme: light)" content="#fff" data-scheme="light">
    <meta name="theme-color" media="(prefers-color-scheme: dark)" content="#000" data-scheme="dark">`
  document.body.innerHTML = ['system', 'light', 'dark']
    .map((v) => `<label><input type="radio" name="theme" value="${v}" ${v === 'system' ? 'checked' : ''}>${v}</label>`)
    .join('')
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('the theme switch', () => {
  it('follows the system until a choice is made, and marks that the switch can work', () => {
    load()
    expect(root.hasAttribute('data-theme')).toBe(false)
    expect(root.hasAttribute('data-js')).toBe(true)
    expect(checked()).toBe('system')
    expect(media()).toEqual(['(prefers-color-scheme: light)', '(prefers-color-scheme: dark)'])
  })

  it('applies a remembered choice before the page is parsed, and checks its button once it is', () => {
    localStorage.setItem('jabara-theme', 'dark')
    new Function(script)()
    expect(root.dataset.theme).toBe('dark')
    expect(media()).toEqual(['not all', 'all'])
    document.dispatchEvent(new Event('DOMContentLoaded'))
    expect(checked()).toBe('dark')
  })

  it('remembers a choice, and forgets it when the system is chosen again', () => {
    load()
    choose('light')
    expect(root.dataset.theme).toBe('light')
    expect(localStorage.getItem('jabara-theme')).toBe('light')
    expect(media()).toEqual(['all', 'not all'])
    choose('system')
    expect(root.hasAttribute('data-theme')).toBe(false)
    expect(localStorage.getItem('jabara-theme')).toBeNull()
    expect(media()).toEqual(['(prefers-color-scheme: light)', '(prefers-color-scheme: dark)'])
  })

  it('ignores a stored value it does not know', () => {
    localStorage.setItem('jabara-theme', 'sepia')
    load()
    expect(root.hasAttribute('data-theme')).toBe(false)
    expect(checked()).toBe('system')
  })

  it('still switches when the browser refuses storage', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new DOMException('denied', 'SecurityError')
    })
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('denied', 'SecurityError')
    })
    expect(load).not.toThrow()
    choose('dark')
    expect(root.dataset.theme).toBe('dark')
  })
})

describe('a choice made elsewhere', () => {
  it('reaches a page open in another tab, and a page restored from the cache', () => {
    load()
    localStorage.setItem('jabara-theme', 'dark')
    window.dispatchEvent(new StorageEvent('storage', { key: 'jabara-theme', newValue: 'dark' }))
    expect(root.dataset.theme).toBe('dark')
    expect(checked()).toBe('dark')
    localStorage.removeItem('jabara-theme')
    window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true }))
    expect(root.hasAttribute('data-theme')).toBe(false)
    expect(checked()).toBe('system')
  })
})
