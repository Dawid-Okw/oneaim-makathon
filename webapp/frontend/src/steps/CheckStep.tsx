import { keepPreviousData, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { ArrowRight, Plus, RefreshCw, X } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useMemo, useState, type ReactNode } from 'react'
import { SetSwitch } from '../components/SetSwitch'
import { Button, MultiSelect, Notice } from '../components/ui'
import { api, type Condition, type Config, type Filters, type Profile, type Quote } from '../lib/api'
import { colorsOf, type Color } from '../lib/colors'
import { number, pieces, status } from '../lib/format'
import { useStore } from '../lib/store'

const BASIS = { stated: 'Named in the note', inferred: 'Concluded from findings', unsupported: 'Not supported by the note' }

export function CheckStep({ config }: { config: Config }) {
  const { note, profile, original, problem, saved, update, search } = useStore()
  const [active, setActive] = useState<string | null>(null)
  const colors = useMemo(() => (original ? colorsOf(original) : new Map<string, Color>()), [original])
  if (!profile || !original) return null

  const change = (p: Partial<Profile>) => update({ profile: { ...profile, ...p } })
  const main = profile.conditions.find((c) => c.role === 'main')
  const others = profile.conditions.filter((c) => c.role !== 'main')
  const edited = profile !== original

  return (
    <div className="pt-10">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[1.9rem] font-semibold tracking-[-0.025em]">Check the patient profile</h1>
          <p className="mt-1.5 text-ink-2">The search uses these details. Each color shows where a detail comes from in the note.</p>
        </div>
        {edited && <Button kind="quiet" onClick={() => update({ profile: original })}>Undo changes</Button>}
      </div>
      <div className="mt-5 space-y-3 empty:hidden">
        {problem && <Notice tone="bad">{problem}</Notice>}
        {profile.error && <Notice tone="warn">The quotes from the note are missing. Please check the details against the note yourself.</Notice>}
      </div>

      <div className="mt-7 grid gap-x-12 gap-y-8 lg:grid-cols-[1.15fr_1fr]">
        <NoteText note={note} profile={profile} colors={colors} active={active} onActive={setActive} />

        <div className="space-y-1">
          <div className="grid grid-cols-2 gap-3">
            <Field id="age" color={colors.get('age')} active={active} onActive={setActive} label="Age in years" flag={profile.age.needs_review && 'Please check'}>
              <AgeInput value={profile.age.value} onChange={(value) => change({ age: { ...profile.age, value, needs_review: false } })} />
            </Field>
            <Field id="sex" color={colors.get('sex')} active={active} onActive={setActive} label="Sex" flag={profile.sex.needs_review && 'Please check'}>
              <select aria-label="Sex" value={profile.sex.value ?? ''} onChange={(e) => change({ sex: { ...profile.sex, value: (e.target.value || null) as 'F' | 'M' | null, needs_review: false } })} className="w-full bg-transparent text-[1.02rem] font-medium outline-none">
                <option value="F">Female</option>
                <option value="M">Male</option>
                <option value="">Not stated</option>
              </select>
            </Field>
          </div>
          <Main key={original.conditions[0]?.name} main={main} color={colors.get('main')} active={active} onActive={setActive}
            onChange={(c) => change({ conditions: [c, ...others] })} />
          <div className="px-4 pt-4">
            <h2 className="text-[0.88rem] text-ink-3">Other conditions and findings</h2>
            <ul className="mt-2.5 flex flex-wrap gap-2">
              <AnimatePresence initial={false}>
                {others.map((c) => {
                  const color = colors.get(c.name)
                  const on = active === c.name
                  return (
                  <motion.li key={c.name} layout initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.9 }} transition={{ duration: 0.18 }}
                    tabIndex={0} title={why(c)} onMouseEnter={() => setActive(c.name)} onMouseLeave={() => setActive(null)} onFocus={() => setActive(c.name)} onBlur={() => setActive(null)}
                    style={color && { backgroundColor: on ? color.strong : color.soft }}
                    className={clsx('flex items-center gap-1 rounded-lg py-1 pr-1 pl-3 text-[0.95rem] transition-colors', !color && 'bg-mist', color && on && 'text-white')}>
                    {c.name}
                    <button type="button" aria-label={`Remove ${c.name}`} onClick={() => { setActive(null); change({ conditions: profile.conditions.filter((x) => x !== c) }) }} className="rounded-md p-1 opacity-55 hover:opacity-100">
                      <X className="size-3.5" />
                    </button>
                  </motion.li>
                  )
                })}
              </AnimatePresence>
              <li><AddCondition onAdd={(name) => !profile.conditions.some((c) => c.name.toLowerCase() === name.toLowerCase()) && change({ conditions: [...profile.conditions, blank(name, 'other')] })} /></li>
            </ul>
          </div>
        </div>
      </div>

      <Scope config={config} ready={!!main?.name.trim()} onSearch={search} />
      {saved && edited && <div className="mt-4"><Notice>A saved run shows the search as it was recorded. Your changes to the profile only count in Live mode.</Notice></div>}
    </div>
  )
}

const blank = (name: string, role: 'main' | 'other'): Condition => ({ name, role, synonyms: [], basis: null, reasoning: '', evidence: [], needs_review: false })
const why = (c: Condition) => [c.basis && BASIS[c.basis], c.reasoning].filter(Boolean).join('. ') || undefined

function Field({ id, color, label, flag, active, onActive, children, note }: { id: string; color?: Color; label: string; flag?: string | false; active: string | null; onActive: (id: string | null) => void; children: ReactNode; note?: ReactNode }) {
  return (
    <div onMouseEnter={() => onActive(id)} onMouseLeave={() => onActive(null)} onFocus={() => onActive(id)} onBlur={() => onActive(null)}
      style={color && active === id ? { borderColor: color.strong, backgroundColor: `${color.soft}59` } : undefined}
      className={clsx('rounded-xl border px-4 py-2.5 transition-colors', active !== id ? 'border-transparent' : !color && 'border-line bg-mist')}>
      <div className="flex justify-between gap-2 text-[0.88rem] text-ink-3">
        <span className="flex items-center gap-2">
          {color && <span aria-hidden className="size-2.5 rounded-full" style={{ backgroundColor: color.strong }} />}
          {label}
        </span>
        {flag && <span className="font-medium text-warn">{flag}</span>}
      </div>
      <div className="mt-0.5 border-b border-line pb-1 focus-within:border-brand">{children}</div>
      {note && <div className="mt-1.5 text-[0.88rem] leading-snug text-ink-3">{note}</div>}
    </div>
  )
}

function AgeInput({ value, onChange }: { value: number | null; onChange: (value: number | null) => void }) {
  const [text, setText] = useState(value === null ? '' : String(Math.round(value * 100) / 100))
  return (
    <input aria-label="Age in years" inputMode="decimal" value={text} placeholder="Not stated" className="w-full bg-transparent text-[1.02rem] font-medium outline-none"
      onChange={(e) => {
        const next = e.target.value.replace(',', '.')
        if (!/^\d{0,3}(\.\d{0,2})?$/.test(next)) return
        setText(next)
        onChange(next === '' || next === '.' ? null : Number(next))
      }} />
  )
}

function Main({ main, color, active, onActive, onChange }: { main?: Condition; color?: Color; active: string | null; onActive: (id: string | null) => void; onChange: (c: Condition) => void }) {
  const c = main ?? blank('', 'main')
  const [synonyms, setSynonyms] = useState(c.synonyms.join(', '))
  return (
    <>
      <Field id="main" color={color} active={active} onActive={onActive} label="Main diagnosis" flag={!c.name.trim() ? 'Required' : c.needs_review && 'Please check'} note={why(c)}>
        <input aria-label="Main diagnosis" value={c.name} onChange={(e) => onChange({ ...c, name: e.target.value, needs_review: false })} className="w-full bg-transparent text-[1.15rem] font-semibold outline-none" />
      </Field>
      <Field id="synonyms" active={active} onActive={onActive} label="Also known as, separated by commas">
        <input aria-label="Also known as" value={synonyms} placeholder="None" className="w-full bg-transparent text-[1.02rem] font-medium outline-none"
          onChange={(e) => {
            setSynonyms(e.target.value)
            onChange({ ...c, synonyms: e.target.value.split(',').map((x) => x.trim()).filter(Boolean) })
          }} />
      </Field>
    </>
  )
}

function AddCondition({ onAdd }: { onAdd: (name: string) => void }) {
  const [text, setText] = useState('')
  const add = () => {
    if (text.trim()) onAdd(text.trim())
    setText('')
  }
  return (
    <form onSubmit={(e) => { e.preventDefault(); add() }} className="flex items-center gap-1 rounded-lg border border-dashed border-sky py-[3px] pr-1 pl-3 focus-within:border-solid focus-within:border-brand">
      <input aria-label="Add a condition" value={text} maxLength={80} onChange={(e) => setText(e.target.value)} onBlur={add} placeholder="Add a condition" className="w-34 bg-transparent text-[0.95rem] outline-none placeholder:text-ink-3" />
      <button type="submit" aria-label="Add" className="rounded-md p-1 text-brand"><Plus className="size-4" /></button>
    </form>
  )
}

/** The note with every quoted passage marked. Pointing at a passage lights up its field, and the other way round. */
function NoteText({ note, profile, colors, active, onActive }: { note: string; profile: Profile; colors: Map<string, Color>; active: string | null; onActive: (id: string | null) => void }) {
  const parts = useMemo(() => {
    const marks = (key: string, quotes: Quote[]) => quotes.map((q) => ({ key, start: q.start, end: q.end }))
    return pieces(note, [
      ...marks('age', profile.age.evidence), ...marks('sex', profile.sex.evidence),
      ...profile.conditions.flatMap((c) => marks(c.role === 'main' ? 'main' : c.name, c.evidence)),
    ])
  }, [note, profile])
  const found = !!active && parts.some((p) => p.keys.includes(active))
  return (
    <div className="self-start rounded-2xl bg-mist px-6 py-5 lg:sticky lg:top-24">
      <p className="scroll-quiet max-h-[60vh] overflow-y-auto text-[1.02rem] leading-[1.85] whitespace-pre-wrap">
        {parts.map((p, i) => {
          if (!p.keys.length) return <span key={i} className={clsx('transition-opacity duration-200', found && 'opacity-55')}>{p.text}</span>
          // A passage can support several details: it shows the first, or the one pointed at.
          const on = !!active && p.keys.includes(active)
          const color = colors.get(on ? active : p.keys[0])
          return (
            <mark key={i} onMouseEnter={() => onActive(p.keys[0])} onMouseLeave={() => onActive(null)} style={{ backgroundColor: on ? color?.strong : color?.soft }}
              className={clsx('rounded-[4px] box-decoration-clone px-0.5 py-0.5 transition duration-200', on ? 'text-white' : 'text-ink', found && !on && 'opacity-45')}>
              {p.text}
            </mark>
          )
        })}
      </p>
    </div>
  )
}

/** Where to search: trial set, filters, how many trials get the full check. */
function Scope({ config, ready, onSearch }: { config: Config; ready: boolean; onSearch: () => void }) {
  const { set, filters, top, fresh, saved, update } = useStore()
  const client = useQueryClient()
  const [refresh, setRefresh] = useState<'idle' | 'busy' | string>('idle')
  const current = config.sets.find((s) => s.name === set)!
  const { facets } = current
  const { data } = useQuery({ queryKey: ['count', set, filters, current.fetched], queryFn: () => api.count(set, filters), placeholderData: keepPreviousData })
  const count = data?.count
  const filter = (change: Partial<Filters>) => update({ filters: { ...filters, ...change } })
  const german = set === 'germany'
  const inGermany = german || (filters.countries.length === 1 && filters.countries[0] === 'Germany')

  return (
    <section aria-labelledby="scope" className="mt-12 rounded-2xl border border-line p-6 sm:p-7">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <h2 id="scope" className="text-[1.25rem] font-semibold tracking-[-0.015em]">Trials to search</h2>
        {german && !saved && (
          <button type="button" disabled={refresh === 'busy'} className="inline-flex items-center gap-2 rounded-lg px-2 py-1 text-[0.9rem] text-ink-2 enabled:hover:bg-mist disabled:opacity-60"
            onClick={async () => {
              setRefresh('busy')
              try {
                await api.refresh()
                await client.invalidateQueries({ queryKey: ['config'] })
                setRefresh('idle')
              } catch (e) {
                setRefresh((e as Error).message)
              }
            }}>
            <RefreshCw className={clsx('size-3.5', refresh === 'busy' && 'animate-spin')} aria-hidden />
            {refresh === 'busy' ? 'Loading from ClinicalTrials.gov' : 'Update from ClinicalTrials.gov'}
          </button>
        )}
      </div>
      <div className="mt-4"><SetSwitch sets={config.sets} locked={saved} /></div>

      <div className="mt-5 flex flex-wrap gap-2.5">
        {!german && (
          <MultiSelect label="Country" all="Any" disabled={saved} groups={[{ options: facets.countries }]} value={filters.countries}
            onChange={(countries) => filter({ countries, cities: countries.length === 1 && countries[0] === 'Germany' ? filters.cities : [] })}
            footer={
              <label className="flex items-start gap-2.5">
                <input type="checkbox" className="mt-0.5 size-4 accent-brand" checked={filters.unknown_country} onChange={(e) => filter({ unknown_country: e.target.checked })} />
                <span>Also show the {number(facets.no_country)} trials without a listed country</span>
              </label>
            } />
        )}
        {inGermany && <MultiSelect label="City" all="All of Germany" disabled={saved} groups={[{ options: facets.cities }]} value={filters.cities} onChange={(cities) => filter({ cities })} />}
        <MultiSelect label="Category" all="Any" disabled={saved} value={filters.categories} onChange={(categories) => filter({ categories })}
          groups={[
            { title: 'Treatment or supportive care', options: facets.categories.filter((c) => c.helps) },
            { title: 'Other studies', options: facets.categories.filter((c) => !c.helps) },
          ]} />
        {!german && <MultiSelect label="Status" all="Any" disabled={saved} groups={[{ options: facets.statuses }]} value={filters.statuses} onChange={(statuses) => filter({ statuses })} format={status} />}
      </div>

      <div className="mt-6 space-y-3 empty:hidden">
        {refresh !== 'idle' && refresh !== 'busy' && <Notice tone="bad">{refresh}</Notice>}
        {!saved && count === 0 && <Notice tone="warn">No trial passes these filters. Remove one to continue.</Notice>}
        {!saved && count !== undefined && count > 0 && count < 100 && (
          <Notice tone="warn">Only {number(count)} {count === 1 ? 'trial passes' : 'trials pass'} these filters, for all diseases together. The lower places may not fit this patient.</Notice>
        )}
      </div>

      <div className="mt-6 flex flex-wrap items-center justify-between gap-x-8 gap-y-5 border-t border-line pt-6">
        <div className="flex flex-wrap items-center gap-x-8 gap-y-3">
          <p aria-live="polite"><span className="text-[1.5rem] font-semibold tracking-tight tabular-nums">{count === undefined ? '–' : number(saved ? current.total : count)}</span> <span className="text-ink-2">trials to search</span></p>
          {!saved && (
            <label className="flex items-center gap-3 text-[0.95rem] text-ink-2">
              Check the best
              <input type="range" min={5} max={german ? 75 : 150} step={5} value={top} onChange={(e) => update({ top: Number(e.target.value) })} className="w-36 accent-brand" />
              <span className="w-8 font-semibold text-ink tabular-nums">{top}</span>
            </label>
          )}
          {!saved && (
            <label className="flex items-center gap-2.5 text-[0.95rem] text-ink-2" title="Trials that were already checked for this exact note are normally loaded instead of checked again.">
              <input type="checkbox" checked={fresh} onChange={(e) => update({ fresh: e.target.checked })} className="size-4 accent-brand" />
              Calculate everything again
            </label>
          )}
        </div>
        <Button onClick={onSearch} disabled={!ready || (!saved && !count) || refresh === 'busy'} className="px-6 py-3">
          Find matching trials <ArrowRight className="size-4" aria-hidden />
        </Button>
      </div>
    </section>
  )
}
