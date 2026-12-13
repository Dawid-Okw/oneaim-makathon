// What the backend (webapp/api/main.py) sends and expects.

export type SetName = 'germany' | 'research'
export type ServerState = 'unknown' | 'ready' | 'starting' | 'unauthorized' | 'offline'
export type Verdict = 'eligible' | 'excluded' | 'irrelevant' | 'failed'

export interface Facet { value: string; count: number; helps?: boolean }
export interface TrialSet {
  name: SetName
  label: string
  total: number
  fetched: string
  top: number
  facets: { countries: Facet[]; no_country: number; cities: Facet[]; categories: Facet[]; statuses: Facet[] }
}
export interface Example { id: string; title: string; who: string; note: string; saved: SetName[] }
export interface Config { examples: Example[]; sets: TrialSet[]; dictation: boolean }

export interface Filters {
  countries: string[]
  cities: string[]
  categories: string[]
  statuses: string[]
  unknown_country: boolean
}
export const NO_FILTERS: Filters = { countries: [], cities: [], categories: [], statuses: [], unknown_country: false }

export interface Quote { text: string; start: number; end: number }
export interface Condition {
  name: string
  role: 'main' | 'other'
  synonyms: string[]
  basis: 'stated' | 'inferred' | 'unsupported' | null
  reasoning: string
  evidence: Quote[]
  needs_review: boolean
}
export interface Profile {
  age: { value: number | null; evidence: Quote[]; needs_review: boolean }
  sex: { value: 'F' | 'M' | null; evidence: Quote[]; needs_review: boolean }
  conditions: Condition[]
  error: string | null
}
export interface ReadResult { profile: Profile; sentences: string[]; recorded: string | null }

export interface Criterion { text: string; label: string | null; reason: string; sentences: number[] }
export interface Meta {
  status?: string
  category?: string
  helps?: boolean
  countries?: string[]
  cities?: string[]
  sponsor?: string | null
  start?: string | null
  updated?: string | null
  official_title?: string | null
  sex?: string | null
  min_age?: string | null
  max_age?: string | null
  outcomes?: string[]
  sites?: { facility: string | null; city: string | null; status: string | null }[]
  contacts?: { name: string | null; phone: string | null; email: string | null }[]
}
export interface Trial {
  id: string
  title: string
  phase: string
  summary: string
  drugs: string[]
  diseases: string[]
  enrollment: string
  meta: Meta
  verdict: Verdict
  score: number
  p: [number, number, number] | null // not relevant, excluded, eligible
  error: string | null
  criteria: { inclusion: Criterion[]; exclusion: Criterion[] }
  label: string | null
}

export interface FilterInfo {
  total: number
  passed: number
  wrong_age_or_sex: number
  filter: 'embeddings' | 'words'
  candidates: { id: string; title: string }[]
}
export type RunEvent =
  | { kind: 'filter'; value: FilterInfo }
  | { kind: 'waiting'; value: { known: number } } // until the model server has started
  | { kind: 'ranker'; value: { lora: boolean } }
  | { kind: 'checked'; value: string }
  | { kind: 'trial'; value: Trial }
  | { kind: 'explanation'; value: { trial_id: string; text: string } }
  | { kind: 'done'; value: { seconds: number; failed: number; reused: number } }
  | { kind: 'failed'; value: string }

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message)
  }
}

async function call<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, options)
  } catch {
    throw new Error('The TrialScout backend does not answer. Is it running?')
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(typeof body?.detail === 'string' ? body.detail : `The request failed (${response.status}).`, response.status)
  }
  return response.status === 204 ? (undefined as T) : response.json()
}

const post = <T>(path: string, body?: unknown) =>
  call<T>(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })

export const api = {
  config: () => call<Config>('/config'),
  server: () => call<{ state: ServerState }>('/server'),
  read: (body: { note: string; set: SetName; saved: boolean }) => post<ReadResult>('/read', body),
  count: (set: SetName, filters: Filters) => post<{ count: number }>('/count', { set, filters }),
  start: (body: { note: string; profile: Profile; set: SetName; filters: Filters; top: number; saved: boolean; fresh: boolean }) =>
    post<{ id: string }>('/runs', body),
  stop: (id: string) => call<void>(`/runs/${id}`, { method: 'DELETE' }),
  refresh: () => post<TrialSet>('/refresh'),
  dictationStart: () => post<{ id: string }>('/dictation'),
  dictationAudio: (id: string, audio: Float32Array<ArrayBuffer>) =>
    call<{ text: string }>(`/dictation/${id}/audio`, { method: 'POST', body: audio }),
  dictationStop: (id: string) => post<{ text: string }>(`/dictation/${id}/stop`),
}
