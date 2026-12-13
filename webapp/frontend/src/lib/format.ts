import type { Criterion, Facet, Profile, Trial, Verdict } from './api'

export const number = (n: number) => n.toLocaleString('en-US')

/** "2026-12-13" or an ISO time as "13 Dec 2026"; "2024-05" as "May 2024". */
export function date(text?: string | null): string {
  if (!text) return 'Not listed'
  const [year, month, day] = text.slice(0, 10).split('-').map(Number)
  const name = month ? new Date(year, month - 1, 1).toLocaleString('en-GB', { month: 'short' }) : ''
  return [day, name, year].filter(Boolean).join(' ')
}

/** "ACTIVE_NOT_RECRUITING" as "Active, not recruiting" */
export function status(value?: string | null): string {
  if (!value) return 'Status not listed'
  if (value === 'ACTIVE_NOT_RECRUITING') return 'Active, not recruiting'
  if (value === 'UNKNOWN') return 'Status unknown'
  const text = value.replaceAll('_', ' ').toLowerCase()
  return text[0].toUpperCase() + text.slice(1)
}

const SHORT: Record<string, string> = {
  'Drug or biologic, Phase 1 to 3': 'Drug or biologic',
  'Drug or biologic, Phase 4 or no phase': 'Drug or biologic',
  'Surgery, procedure or radiation': 'Procedure',
  'Exercise, therapy, self-management, other': 'Therapy or exercise',
  'Supportive care (symptoms, side effects)': 'Supportive care',
  'Observational study': 'Observational',
  'Prevention (vaccines, complications)': 'Prevention',
  'Other or no purpose given': 'Purpose not given',
}
export const category = (name?: string) => (name ? (SHORT[name] ?? name) : 'Category not listed')

export const VERDICT: Record<Verdict, { text: string; tone: Tone }> = {
  eligible: { text: 'Likely eligible', tone: 'good' },
  excluded: { text: 'Likely excluded', tone: 'bad' },
  irrelevant: { text: 'Not relevant', tone: 'neutral' },
  failed: { text: 'Not checked', tone: 'neutral' },
}
export type Tone = 'good' | 'bad' | 'neutral' | 'brand'

export type Outcome = 'met' | 'unmet' | 'unclear' | 'na'
/** "1 conflict", "3 conflicts" */
export const counted = (o: Outcome, n: number) =>
  `${n} ${{ met: n === 1 ? 'fits' : 'fit', unmet: n === 1 ? 'conflict' : 'conflicts', unclear: 'unclear', na: n === 1 ? 'does not apply' : 'do not apply' }[o]}`
export const duration = (s: number) => (s < 90 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`)

export const OUTCOME: Record<Outcome, string> = { met: 'Fits', unmet: 'Conflict', unclear: 'Unclear', na: 'Does not apply' }

export function outcome(c: Criterion): Outcome {
  if (c.label === 'included' || c.label === 'not excluded') return 'met'
  if (c.label === 'not included' || c.label === 'excluded') return 'unmet'
  return c.label === 'not applicable' ? 'na' : 'unclear'
}

export function tally(t: Trial): Record<Outcome, number> {
  const n = { met: 0, unmet: 0, unclear: 0, na: 0 }
  for (const c of [...t.criteria.inclusion, ...t.criteria.exclusion]) n[outcome(c)]++
  return n
}

export function patient(p: Profile): string {
  const age = p.age.value === null ? '' : p.age.value < 2 ? `${Math.round(p.age.value * 12)}-month-old` : `${Math.floor(p.age.value)}-year-old`
  const sex = p.sex.value === 'F' ? 'female' : p.sex.value === 'M' ? 'male' : 'patient'
  return [age, sex].filter(Boolean).join(' ')
}

/** Best first. Equal scores keep the order of the trial filter, as in the evaluation. */
export function ranked(results: Trial[], candidates: { id: string }[]): Trial[] {
  const place = new Map(candidates.map((c, i) => [c.id, i]))
  return [...results].sort((a, b) => b.score - a.score || (place.get(a.id) ?? 0) - (place.get(b.id) ?? 0))
}

/** The patient's passages, cut where marks start and end. Offsets count characters as Python does. */
export function pieces(note: string, marks: { key: string; start: number; end: number }[]) {
  const chars = Array.from(note)
  const cuts = [...new Set([0, chars.length, ...marks.flatMap((m) => [m.start, m.end])])].sort((a, b) => a - b)
  return cuts.slice(0, -1).map((from, i) => ({
    text: chars.slice(from, cuts[i + 1]).join(''),
    keys: marks.filter((m) => m.start <= from && cuts[i + 1] <= m.end).map((m) => m.key),
  }))
}

export const sum = (facets: Facet[]) => facets.reduce((n, f) => n + f.count, 0)
