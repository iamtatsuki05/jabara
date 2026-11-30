import { expect, type Page } from '@playwright/test'

interface Shifts {
  /** The browser's own layout-shift scores, or null where it has none: only Chromium implements the entry type. */
  reported: number[] | null
  /** The score of each frame in which something moved, computed in the page by the same formula, in every browser. */
  computed: number[]
  /** What moved, for the failure message. */
  moved: string[]
  /** Whether the page painted, which starts the computed scores. */
  painted: boolean
}

/**
 * Score, from the page's first paint, how far its layout moves. Chromium reports layout shifts to a
 * PerformanceObserver; Firefox and WebKit do not, so the page also scores each frame itself, as the Layout Instability
 * spec does: an element in the viewport whose layout position (its offsets, without transforms or scrolling) moved by
 * 3 px or more is unstable, and the frame scores the area its old and new boxes cover, as a share of the viewport,
 * times the longest move, as a share of the viewport's longer side. A move within 500 ms of a key or pointer press
 * does not count.
 */
export async function watchShifts(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const shifts: Shifts = { reported: null, computed: [], moved: [], painted: false }
    ;(window as unknown as { shifts: Shifts }).shifts = shifts
    if (PerformanceObserver.supportedEntryTypes.includes('layout-shift')) {
      const reported: number[] = []
      shifts.reported = reported
      new PerformanceObserver((list) => {
        for (const e of list.getEntries() as (PerformanceEntry & { value: number; hadRecentInput: boolean })[]) {
          if (!e.hadRecentInput) reported.push(e.value)
        }
      }).observe({ type: 'layout-shift', buffered: true })
    }
    let input = -Infinity
    for (const type of ['keydown', 'pointerdown']) addEventListener(type, () => (input = performance.now()), true)
    const offsets = (el: HTMLElement): [number, number] => {
      let x = 0
      let y = 0
      for (let e: HTMLElement | null = el; e; e = e.offsetParent as HTMLElement | null) {
        x += e.offsetLeft
        y += e.offsetTop
      }
      return [x, y]
    }
    const name = (el: Element) => `${el.tagName.toLowerCase()}${el.id ? `#${el.id}` : ''}${typeof el.className === 'string' && el.className.trim() ? `.${el.className.trim().split(/\s+/).join('.')}` : ''}`
    const CELL = 4 // the union of the boxes is counted on a grid of 4 px cells
    type Seen = { x: number; y: number; box: DOMRect }
    let last = new Map<Element, Seen>()
    const frame = (now: number) => {
      const seen = new Map<Element, Seen>()
      const cells = new Set<number>()
      const columns = Math.ceil(innerWidth / CELL)
      const cover = (b: DOMRect) => {
        for (let cy = Math.max(0, Math.floor(b.top / CELL)); cy < Math.min(Math.ceil(innerHeight / CELL), Math.ceil(b.bottom / CELL)); cy++) {
          for (let cx = Math.max(0, Math.floor(b.left / CELL)); cx < Math.min(columns, Math.ceil(b.right / CELL)); cx++) cells.add(cy * columns + cx)
        }
      }
      const inView = (b: DOMRect) => b.bottom > 0 && b.top < innerHeight && b.right > 0 && b.left < innerWidth && b.width * b.height > 0
      let distance = 0
      const moved: string[] = []
      for (const el of document.querySelectorAll<HTMLElement>('body *')) {
        if (!(el instanceof HTMLElement) || el.offsetParent === null) continue
        const [x, y] = offsets(el)
        const box = el.getBoundingClientRect()
        seen.set(el, { x, y, box })
        const before = last.get(el)
        if (!before || !(inView(box) || inView(before.box))) continue
        const d = Math.max(Math.abs(x - before.x), Math.abs(y - before.y))
        if (d < 3) continue
        distance = Math.max(distance, d)
        cover(before.box)
        cover(box)
        moved.push(`${name(el)} from ${before.x},${before.y} to ${x},${y}`)
      }
      if (moved.length && now - input > 500) {
        shifts.computed.push(((cells.size * CELL * CELL) / (innerWidth * innerHeight)) * (distance / Math.max(innerWidth, innerHeight)))
        shifts.moved.push(...moved)
      }
      last = seen
      requestAnimationFrame(frame)
    }
    // Only what was painted can be seen to move. Asked for positions before the first paint, Firefox lays the page out
    // without its stylesheets or fonts, and the scores would count moves no one saw.
    new PerformanceObserver((list, observer) => {
      if (!list.getEntriesByName('first-contentful-paint').length) return
      observer.disconnect()
      shifts.painted = true
      requestAnimationFrame(frame)
    }).observe({ type: 'paint', buffered: true })
  })
}

/** The page has moved less than the budget: by the browser's own scores where it reports them, and by the computed ones. */
export async function expectStill(page: Page, budget = 0.02): Promise<void> {
  const { reported, computed, moved, painted } = await page.evaluate(() => (window as unknown as { shifts: Shifts }).shifts)
  expect(painted, 'the page reported its first paint, so the computed scores started').toBe(true)
  const sum = (scores: number[]) => scores.reduce((a, b) => a + b, 0)
  if (reported) expect(sum(reported), `layout shifts ${JSON.stringify(reported)}`).toBeLessThan(budget)
  expect(sum(computed), `computed shifts ${JSON.stringify(computed)} of ${JSON.stringify(moved)}`).toBeLessThan(budget)
}
