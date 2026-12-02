// PROBE ONLY: one load of the runtime per test, in a fresh context as every test of demo.spec.ts gets, repeated with
// --repeat-each. The test ends when the page starts to read the checkpoint, that is when the worker said it is ready.
import { expect, test } from './cdn-fixture'

test('probe: the runtime loads', async ({ page }) => {
  await page.goto('demo/')
  await page.getByRole('button', { name: 'Run the demo' }).click()
  await expect(page.locator('#steps li[data-step="read"]')).not.toHaveAttribute('data-status', 'pending', { timeout: 150_000 })
})
