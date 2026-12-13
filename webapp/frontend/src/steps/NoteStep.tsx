import clsx from 'clsx'
import { ArrowRight, LoaderCircle } from 'lucide-react'
import { useEffect } from 'react'
import { Dictation } from '../components/Dictation'
import { SetSwitch } from '../components/SetSwitch'
import { Button, Notice } from '../components/ui'
import type { Config, SetName } from '../lib/api'
import { useStore } from '../lib/store'

export function NoteStep({ config }: { config: Config }) {
  const { note, saved, set, busy, problem, update, read, useSet } = useStore()
  const example = config.examples.find((e) => e.note === note)
  const available: SetName[] | undefined = saved ? (example?.saved ?? []) : undefined
  const missing = saved && note.trim() !== '' && !available!.length

  // A saved run belongs to one trial set: choose one that has it.
  useEffect(() => {
    if (saved && available?.length && !available.includes(set)) useSet(available[0], config.sets.find((s) => s.name === available[0])!.top)
  }, [saved, available, set, useSet, config.sets])

  return (
    <div className="mx-auto max-w-[52rem] pt-12 sm:pt-20">
      <h1 className="text-[2.1rem] leading-[1.12] font-semibold tracking-[-0.03em] text-balance sm:text-[2.9rem]">The right clinical trial for your patient</h1>
      <p className="mt-4 max-w-[60ch] text-[1.08rem] leading-relaxed text-ink-2">
        Enter a patient note. TrialScout checks each trial's criteria against it and shows the reason for every answer.
      </p>

      <div className="mt-9 rounded-2xl border border-line bg-white shadow-[0_10px_40px_-18px_rgb(14_40_65/0.22)] transition-shadow focus-within:border-sky focus-within:shadow-[0_14px_48px_-16px_rgb(47_91_208/0.32)]">
        <label htmlFor="note" className="sr-only">Patient note</label>
        <textarea id="note" value={note} disabled={!!busy} maxLength={20000} onChange={(e) => update({ note: e.target.value, problem: null })}
          placeholder="Age, sex, diagnoses, history, findings, medication"
          className="scroll-quiet block h-60 w-full resize-none rounded-t-2xl bg-transparent px-6 py-5 text-[1.02rem] leading-relaxed outline-none placeholder:text-ink-3 disabled:text-ink-2" />
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-4 py-3">
          <SetSwitch sets={config.sets} only={available?.length ? available : undefined} />
          <div className="flex items-center gap-2">
            {config.dictation && !saved && <Dictation onText={(text) => update({ note: text })} before={note} />}
            <Button onClick={read} disabled={!note.trim() || !!busy || missing}>
              {busy ? <><LoaderCircle className="size-4 animate-spin" aria-hidden /> {busy === 'starting' ? 'Starting server' : 'Reading note'}</> : <>Read note <ArrowRight className="size-4" aria-hidden /></>}
            </Button>
          </div>
        </div>
      </div>

      <div className="mt-4 space-y-3 empty:hidden">
        {problem && <Notice tone="bad">{problem}</Notice>}
        {missing && <Notice tone="warn">There is no saved run for this note. Choose an example marked "saved", or switch to Live.</Notice>}
        {busy === 'starting' && <Notice>The model server sleeps when nobody uses it. It needs about a minute to start, then the note is read.</Notice>}
      </div>

      <section className="mt-10" aria-labelledby="examples">
        <h2 id="examples" className="text-[0.95rem] font-semibold">Example patients</h2>
        <div className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {config.examples.map((e) => {
            const off = saved && !e.saved.length
            return (
              <button key={e.id} type="button" disabled={!!busy || off} aria-pressed={e === example} onClick={() => update({ note: e.note, problem: null })}
                className={clsx('rounded-xl border px-4 py-3 text-left transition disabled:opacity-45', e === example ? 'border-brand bg-mist' : 'border-line enabled:hover:border-sky enabled:hover:bg-mist/60')}>
                <span className="block font-medium">{e.title}</span>
                <span className="text-[0.9rem] text-ink-3">{e.who}{saved && e.saved.length ? ', saved' : ''}</span>
              </button>
            )
          })}
        </div>
      </section>
    </div>
  )
}
