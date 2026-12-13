// An example patient in live mode: everything is already calculated, so no model server is needed.
//   node e2e/known.mjs [http://localhost:8600]
import { chromium } from 'playwright'

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
const problems = []
page.on('pageerror', (e) => problems.push(String(e)))
page.on('request', (r) => r.url().endsWith('/api/server') && problems.push('the model server was contacted'))
await page.goto(process.argv[2] ?? 'http://localhost:8600')
await page.getByRole('button', { name: /Multiple sclerosis/ }).click({ timeout: 180_000 })
await page.getByRole('radio', { name: 'Research dataset' }).click()
let start = Date.now()
await page.getByRole('button', { name: 'Read note' }).click()
await page.getByRole('heading', { name: 'Check the patient profile' }).waitFor()
console.log(`read: ${(Date.now() - start) / 1000} s`)
await page.getByRole('button', { name: 'Find matching trials' }).scrollIntoViewIfNeeded()
await page.waitForTimeout(500)
await page.screenshot({ path: 'screenshots/known-1-scope.png' })
start = Date.now()
await page.getByRole('button', { name: 'Find matching trials' }).click()
await page.getByText('All of them were already calculated').waitFor({ timeout: 60_000 })
console.log(`search: ${(Date.now() - start) / 1000} s`)
await page.waitForTimeout(800)
await page.screenshot({ path: 'screenshots/known-2-results.png' })
console.log(problems.length ? `PROBLEMS:\n${problems.join('\n')}` : 'No problems.')
await browser.close()
process.exit(problems.length ? 1 : 0)
