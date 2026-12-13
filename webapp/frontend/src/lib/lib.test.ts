import { expect, test } from 'vitest'
import type { Profile, Trial } from './api'
import { resample } from './audio'
import { colorsOf } from './colors'
import { date, pieces, ranked, status, tally } from './format'

test('marks overlap and count characters like Python', () => {
  const parts = pieces('😀 20 year old woman', [{ key: 'age', start: 2, end: 13 }, { key: 'x', start: 5, end: 9 }])
  expect(parts.map((p) => p.text)).toEqual(['😀 ', '20 ', 'year', ' old', ' woman'])
  expect(parts.map((p) => p.keys)).toEqual([[], ['age'], ['age', 'x'], ['age'], []])
})

test('equal scores keep the filter order', () => {
  const t = (id: string, score: number) => ({ id, score }) as Trial
  expect(ranked([t('c', 1), t('b', 1), t('a', 2)], [{ id: 'b' }, { id: 'c' }, { id: 'a' }]).map((x) => x.id)).toEqual(['a', 'b', 'c'])
})

test('an exclusion criterion that applies is a conflict', () => {
  const c = (label: string | null) => ({ text: '', label, reason: '', sentences: [] })
  const criteria = { inclusion: [c('included'), c('not included'), c(null)], exclusion: [c('excluded'), c('not excluded'), c('not applicable')] }
  expect(tally({ criteria } as unknown as Trial)).toEqual({ met: 2, unmet: 2, unclear: 1, na: 1 })
})

test('dates and status', () => {
  expect([date('2026-12-13'), date('2024-05'), date(null)]).toEqual(['13 Dec 2026', 'May 2024', 'Not listed'])
  expect(status('NOT_YET_RECRUITING')).toBe('Not yet recruiting')
})

test('resampling keeps length and level', () => {
  const out = resample([new Float32Array(2400).fill(0.5), new Float32Array(2400).fill(0.5)], 48000, 16000)
  expect(out.length).toBe(1600)
  expect(out[800]).toBeCloseTo(0.5)
})

test('every quoted detail has its own color, readable with its text', () => {
  const quote = [{ text: 'x', start: 0, end: 1 }]
  const condition = (name: string, role: string, evidence = quote) => ({ name, role, evidence })
  const others = Array.from({ length: 9 }, (_, i) => condition(`c${i}`, 'other'))
  const profile = { age: { evidence: quote }, sex: { evidence: quote }, conditions: [condition('m', 'main'), condition('not quoted', 'other', []), ...others] }
  const colors = colorsOf(profile as unknown as Profile)
  expect(colors.has('not quoted')).toBe(false)
  expect(new Set([...colors.values()].map((c) => c.soft)).size).toBe(12)

  const light = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((n, v, i) => n + v * [0.2126, 0.7152, 0.0722][i], 0)
  const contrast = (a: string, b: string) => (Math.max(light(a), light(b)) + 0.05) / (Math.min(light(a), light(b)) + 0.05)
  for (const c of colors.values()) {
    expect(contrast(c.strong, '#ffffff')).toBeGreaterThan(4.5)
    expect(contrast(c.soft, '#0e2841')).toBeGreaterThan(4.5)
  }
})
