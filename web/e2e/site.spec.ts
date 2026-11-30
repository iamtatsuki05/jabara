import { expect, test, type Page } from '@playwright/test'

/** The mean of the red, green and blue of the page's background, 0 to 255, however the browser writes the colour. */
const background = (page: Page) =>
  page.evaluate(() => {
    const ctx = document.createElement('canvas').getContext('2d')!
    ctx.fillStyle = getComputedStyle(document.body).backgroundColor
    ctx.fillRect(0, 0, 1, 1)
    const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data
    return (r + g + b) / 3
  })
const isDark = async (page: Page) => (await background(page)) < 64
const PAGES = ['./', 'demo/', 'results/', 'missing/']

test('without a choice, or without scripting, the page follows the system', async ({ browser, baseURL }) => {
  for (const colorScheme of ['light', 'dark'] as const) {
    for (const javaScriptEnabled of [true, false]) {
      const context = await browser.newContext({ baseURL, colorScheme, javaScriptEnabled })
      const page = await context.newPage()
      await page.goto('./')
      expect(await isDark(page), `${colorScheme}, scripting ${javaScriptEnabled}`).toBe(colorScheme === 'dark')
      // The switch needs the head script; without it, it is not offered.
      await expect(page.locator('.theme-switch')).toBeVisible({ visible: javaScriptEnabled })
      await context.close()
    }
  }
})

test('a choice is applied at once, kept across pages and reloads, and undone by Match the system', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' })
  await page.goto('./')
  await page.getByRole('radio', { name: 'Dark' }).check()
  expect(await isDark(page)).toBe(true)
  await expect(page.locator('meta[name="theme-color"][data-scheme="dark"]')).toHaveAttribute('media', 'all')
  await page.getByRole('navigation', { name: 'Site' }).getByRole('link', { name: 'Results' }).click()
  await expect(page.getByRole('radio', { name: 'Dark' })).toBeChecked()
  expect(await isDark(page)).toBe(true)
  await page.reload()
  expect(await isDark(page)).toBe(true)
  await page.getByRole('radio', { name: 'Match the system' }).check()
  expect(await isDark(page)).toBe(false)
  expect(await page.evaluate(() => localStorage.getItem('jabara-theme'))).toBeNull()
})

test('a remembered theme needs no bundle to apply, so it is in place before the first paint and moves nothing', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' })
  await page.addInitScript(() => {
    localStorage.setItem('jabara-theme', 'dark')
    ;(window as unknown as { shifts: number[] }).shifts = []
    new PerformanceObserver((list) => {
      for (const e of list.getEntries() as (PerformanceEntry & { value: number })[]) (window as unknown as { shifts: number[] }).shifts.push(e.value)
    }).observe({ type: 'layout-shift', buffered: true })
  })
  // Only the inline head script runs: every module the page loads is refused.
  await page.route(/\/assets\/.*\.js$/, (route) => route.abort())
  await page.goto('./')
  expect(await isDark(page)).toBe(true)
  await page.unroute(/\/assets\/.*\.js$/)
  await page.reload({ waitUntil: 'networkidle' })
  const shifts = await page.evaluate(() => (window as unknown as { shifts: number[] }).shifts)
  expect(shifts.reduce((a, b) => a + b, 0), `layout shifts ${JSON.stringify(shifts)}`).toBeLessThan(0.02)
})

test('the copy button copies its block from the keyboard, and says so', async ({ page, context, baseURL }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin: new URL(baseURL!).origin })
  await page.goto('./')
  const box = page.locator('.install .code-box')
  const button = box.getByRole('button', { name: 'Copy the install commands' })
  await box.locator('pre').focus()
  await page.keyboard.press('Shift+Tab')
  await expect(button).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(box.getByRole('status')).toHaveText('Copied')
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(await box.locator('pre').textContent())
  await expect(box.getByRole('status')).toHaveText('', { timeout: 4000 })
})

test('the code is highlighted in the colours of each theme', async ({ page }) => {
  for (const colorScheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme })
    await page.goto('./')
    const colours = await page.locator('#panel-codec pre span[style]').evaluateAll((spans) => new Set(spans.map((s) => getComputedStyle(s).color)).size)
    expect(colours, colorScheme).toBeGreaterThanOrEqual(6)
  }
})

test('no page scrolls sideways from 360 to 1920 pixels, the header keeps its rows, and a phone gets 44-pixel targets', async ({ page }) => {
  for (const width of [360, 390, 768, 1440, 1920]) {
    await page.setViewportSize({ width, height: 800 })
    for (const path of PAGES) {
      await page.goto(path)
      expect(await page.evaluate(() => document.documentElement.scrollWidth), `${path} at ${width}`).toBeLessThanOrEqual(width)
    }
  }
  // The switch stays on the brand's row at every width; only the links move to a row of their own.
  for (const width of [360, 768, 1000, 1120, 1440, 1920]) {
    await page.setViewportSize({ width, height: 800 })
    await page.goto('./')
    const middle = async (selector: string) => {
      const box = (await page.locator(selector).boundingBox())!
      return box.y + box.height / 2
    }
    expect(Math.abs((await middle('.site-bar .brand')) - (await middle('.theme-switch'))), `at ${width}`).toBeLessThan(8)
  }
  await page.setViewportSize({ width: 390, height: 800 })
  await page.goto('./')
  const targets = page.locator('.site-nav a, .theme-switch label, .copy, .actions .btn, .site-foot ul a')
  for (const box of await targets.evaluateAll((els) => els.map((e) => e.getBoundingClientRect()))) {
    expect(Math.min(box.width, box.height)).toBeGreaterThanOrEqual(44)
  }
})
