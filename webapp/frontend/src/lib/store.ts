import { create } from 'zustand'
import { api, ApiError, NO_FILTERS, type FilterInfo, type Filters, type Profile, type RunEvent, type ServerState, type SetName, type Trial } from './api'

export type Step = 'note' | 'check' | 'search' | 'results'

interface Search {
  runId: string | null
  info: FilterInfo | null
  checked: Set<string>
  results: Trial[]
  explanations: Record<string, string>
  lora: boolean
  waiting: boolean // for the model server to start
  reused: number // trials that were already calculated
  seconds: number | null // set when everything is finished
}
const NO_SEARCH: Search = { runId: null, info: null, checked: new Set(), results: [], explanations: {}, lora: false, waiting: false, reused: 0, seconds: null }

interface State extends Search {
  step: Step
  saved: boolean
  server: ServerState
  set: SetName
  note: string
  filters: Filters
  top: number
  fresh: boolean // calculate everything again
  profile: Profile | null
  original: Profile | null
  sentences: string[]
  recorded: string | null
  busy: 'starting' | 'reading' | null
  problem: string | null
  go: (step: Step) => void
  update: (change: Partial<State>) => void
  useSaved: (saved: boolean) => void
  useSet: (set: SetName, top: number) => void
  connect: () => Promise<boolean | null> // null: the doctor did something else in the meantime
  read: () => Promise<void>
  search: () => Promise<void>
  stop: () => void
  restart: () => void
}

let source: EventSource | null = null
let attempt = 0 // a newer action makes the answer of an older one worthless
const wait = (ms: number) => new Promise((done) => setTimeout(done, ms))

function close() {
  source?.close()
  source = null
}

export const useStore = create<State>((set, get) => ({
  ...NO_SEARCH,
  step: 'note',
  saved: false,
  server: 'unknown',
  set: 'germany',
  note: '',
  filters: NO_FILTERS,
  top: 25,
  fresh: false,
  profile: null,
  original: null,
  sentences: [],
  recorded: null,
  busy: null,
  problem: null,

  go: (step) => set({ step, problem: null }),
  update: (change) => set(change),

  useSaved: (saved) => {
    attempt++
    set({ saved, busy: null, problem: null })
  },

  useSet: (name, top) => set({ set: name, top, filters: NO_FILTERS, problem: null }),

  // Only called when the doctor wants live mode: asking wakes the server's GPU.
  connect: async () => {
    const mine = ++attempt
    set({ busy: 'starting', problem: null })
    const deadline = Date.now() + 6 * 60_000
    while (mine === attempt) {
      const state = await api.server().then((r) => r.state, () => 'offline' as const)
      if (mine !== attempt) return null
      set({ server: state })
      if (state !== 'starting') break
      if (Date.now() > deadline) break
      await wait(4000)
    }
    if (mine !== attempt) return null
    set({ busy: null })
    return get().server === 'ready'
  },

  read: async () => {
    const { note, saved } = get()
    let mine = ++attempt
    set({ busy: 'reading', problem: null })
    const ask = async () => {
      const r = await api.read({ note, set: get().set, saved })
      if (mine === attempt) set({ profile: r.profile, original: r.profile, sentences: r.sentences, recorded: r.recorded, step: 'check', busy: null })
    }
    try {
      return await ask()
    } catch (e) {
      if (mine !== attempt) return
      if (!(e instanceof ApiError && e.status === 503)) return set({ problem: (e as Error).message, busy: null })
    }
    // This note was not read before, and the model server sleeps: wake it and ask again.
    const ready = await get().connect()
    if (ready === null) return
    if (!ready) {
      const problem = {
        unauthorized: 'The model server rejected the access key. Check TRIALSCOUT_API_KEY in .env, or switch to a saved run.',
        starting: 'The model server takes unusually long to start. Try again, or switch to a saved run.',
      }[get().server as string]
      set({ problem: problem ?? 'The model server cannot be reached. Check the connection, or switch to a saved run.' })
      return
    }
    mine = ++attempt
    set({ busy: 'reading', problem: null })
    try {
      await ask()
    } catch (e) {
      if (mine === attempt) set({ problem: (e as Error).message, busy: null })
    }
  },

  search: async () => {
    const { note, profile, set: name, filters, top, saved, fresh } = get()
    if (!profile) return
    close()
    const mine = ++attempt
    set({ ...NO_SEARCH, checked: new Set(), step: 'search', problem: null })
    let id: string
    try {
      id = (await api.start({ note, profile, set: name, filters, top, saved, fresh })).id
    } catch (e) {
      if (mine === attempt) set({ step: 'check', problem: (e as Error).message })
      return
    }
    if (mine !== attempt) return void api.stop(id).catch(() => {})
    set({ runId: id })
    source = new EventSource(`/api/runs/${id}/events`)
    source.onmessage = (message) => {
      if (mine !== attempt) return
      const event = JSON.parse(message.data) as RunEvent
      if (event.kind === 'failed') {
        close()
        set({ step: 'check', problem: event.value })
      } else {
        if (event.kind === 'done') close()
        set((s) => apply(s, event))
      }
    }
    // The browser reconnects by itself and goes on after the last event, unless the search is gone.
    source.onerror = () => {
      if (mine === attempt && source?.readyState === EventSource.CLOSED) {
        close()
        set({ step: 'check', problem: 'The connection to the search was lost. Please start it again.' })
      }
    }
  },

  stop: () => {
    const { runId } = get()
    attempt++
    close()
    if (runId) api.stop(runId).catch(() => {})
    set({ ...NO_SEARCH, step: 'check' })
  },

  restart: () => {
    const { runId, seconds } = get()
    attempt++
    close()
    if (runId && seconds === null) api.stop(runId).catch(() => {})
    set({ ...NO_SEARCH, step: 'note', note: '', profile: null, original: null, sentences: [], recorded: null, busy: null, problem: null, filters: NO_FILTERS, fresh: false })
  },
}))

export function apply(s: Search, event: RunEvent): Partial<Search> {
  switch (event.kind) {
    case 'filter': return { info: event.value }
    case 'waiting': return { waiting: true }
    case 'ranker': return { lora: event.value.lora, waiting: false }
    case 'checked': return { checked: new Set(s.checked).add(event.value) }
    case 'trial': return { results: [...s.results, event.value] }
    case 'explanation': return { explanations: { ...s.explanations, [event.value.trial_id]: event.value.text } }
    case 'done': return { seconds: event.value.seconds, reused: event.value.reused }
    default: return {}
  }
}
