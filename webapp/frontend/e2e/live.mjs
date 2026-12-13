// Live mode with filters on the German trials, against tests/fake_server.py (no GPU needed).
//   python webapp/tests/fake_server.py      and then: node e2e/live.mjs
import { chromium } from 'playwright'

const browser = await chromium.launch()
const problems = []
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
// A new note while the model server sleeps: /api/read answers 503 once, then the page wakes the server.
let asleep = 0
page.on('console', (m) => {
  if (m.type() !== 'error') return
  if (m.location().url.endsWith('/api/read') && m.text().includes('503') && ++asleep === 1) return
  problems.push(m.text())
})
page.on('pageerror', (e) => problems.push(String(e)))
const shot = (name) => page.screenshot({ path: `screenshots/live-${name}.png` })
const expect = (ok, what) => ok || problems.push(`expected: ${what}`)

await page.goto('http://localhost:8601')
await page.getByLabel('Patient note').fill('A 20 year old woman has multiple sclerosis. Her face is weak on one side.', { timeout: 90_000 })
await page.getByRole('button', { name: 'Read note' }).click()
await page.getByText('Starting model server').waitFor({ timeout: 3000 }).catch(() => console.log('(server was already awake)'))
await shot('1-starting')
await page.getByRole('heading', { name: 'Check the patient profile' }).waitFor({ timeout: 30_000 })

// Profile: remove one condition, add another, undo
await page.getByRole('button', { name: 'Remove facial weakness' }).click()
await page.getByLabel('Add a condition').fill('optic neuritis')
await page.getByLabel('Add a condition').press('Enter')
await page.getByText('optic neuritis').waitFor()

// Filters
const count = async () => Number((await page.locator('p[aria-live] span').first().innerText()).replace(/\D/g, ''))
await page.waitForTimeout(500)
const total = await count()
await page.getByRole('button', { name: /^Category/ }).click()
await page.getByRole('button', { name: 'Select all' }).first().click()
await page.waitForTimeout(600)
const helps = await count()
expect(helps > 0 && helps < total, `fewer trials with a category (${helps} of ${total})`)
await shot('2-category')
await page.keyboard.press('Escape')
await page.getByRole('button', { name: /^City/ }).click()
await page.getByPlaceholder('Search city').fill('muni')
await page.getByRole('checkbox', { name: /Munich/ }).first().click()
await page.waitForTimeout(600)
expect((await count()) < helps, 'fewer trials in one city')
await shot('3-city')
await page.keyboard.press('Escape')

// Research set: country and status
await page.getByRole('radio', { name: 'Research dataset' }).click()
await page.getByRole('button', { name: /^Country/ }).click()
await page.getByPlaceholder('Search country').fill('germ')
await page.getByRole('checkbox', { name: /^Germany/ }).click()
await page.keyboard.press('Escape')
await page.getByRole('button', { name: /^Status/ }).click()
await page.getByRole('checkbox', { name: /^Recruiting/ }).click()
await page.keyboard.press('Escape')
await page.waitForTimeout(600)
expect((await count()) === 43, `43 recruiting research trials in Germany, got ${await count()}`)
await page.getByText('Only 43 trials pass').waitFor()
await shot('4-research')
await page.getByRole('radio', { name: 'Recruiting in Germany' }).click()

// Stop, then a full run
await page.getByRole('button', { name: 'Find matching trials' }).click()
await page.waitForTimeout(4000)
await page.getByRole('button', { name: 'Stop search' }).click()
await page.getByRole('button', { name: 'Find matching trials' }).click({ timeout: 10_000 })
await page.waitForTimeout(5000)
await shot('5-search')
await page.getByRole('button', { name: 'New patient', exact: true }).waitFor({ timeout: 120_000 })
await page.waitForTimeout(1000)
await shot('6-results')
await page.getByRole('tab', { name: 'Trial details' }).click()
await page.getByRole('heading', { name: /Sites in Germany/ }).scrollIntoViewIfNeeded()
await page.waitForTimeout(400)
await shot('7-details')
await page.getByRole('button', { name: 'Change search' }).click()
await page.getByRole('button', { name: 'Remove optic neuritis' }).waitFor() // the edited profile is still there

// The same search again: nothing is calculated twice
await page.getByRole('button', { name: 'Find matching trials' }).click()
await page.getByText('All of them were already calculated').waitFor({ timeout: 20_000 }).catch(() => problems.push('expected: the second search reuses every trial'))
await page.setViewportSize({ width: 390, height: 844 })
await page.getByRole('button', { name: 'TrialScout, start with a new patient' }).click()
await page.getByRole('heading', { name: 'The right clinical trial' }).waitFor()
await page.waitForTimeout(500)
await shot('8-phone')
expect(!(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)), 'no sideways scrolling on a phone')

console.log(problems.length ? `PROBLEMS:\n${problems.join('\n')}` : 'No problems.')
await browser.close()
process.exit(problems.length ? 1 : 0)
