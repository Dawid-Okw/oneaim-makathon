// The recorder with the browser's simulated microphone, against tests/fake_server.py.
import { chromium } from 'playwright'

const browser = await chromium.launch({ args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] })
const page = await browser.newPage()
await page.goto('http://localhost:8601')
await page.getByLabel('Patient note').fill('Typed before.', { timeout: 180_000 })
await page.getByRole('button', { name: 'Dictate' }).click()
await page.waitForTimeout(5000)
const during = await page.getByLabel('Patient note').inputValue()
await page.getByRole('button', { name: 'Stop' }).click()
await page.getByRole('button', { name: 'Dictate' }).waitFor()
const after = await page.getByLabel('Patient note').inputValue()
const seconds = Number(after.match(/([\d.]+) seconds/)?.[1])
console.log({ during, after })
const ok = /^Typed before\. [\d.]+ seconds heard$/.test(during) && seconds > 4 && seconds < 7
console.log(ok ? 'No problems.' : 'PROBLEM: wrong length or text')
await browser.close()
process.exit(ok ? 0 : 1)
