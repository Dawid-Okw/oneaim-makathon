import clsx from 'clsx'
import { ArrowLeft, MapPin } from 'lucide-react'
import { motion } from 'motion/react'
import { useMemo, useState } from 'react'
import { TrialDetail } from '../components/TrialDetail'
import { Button, Notice, Tag } from '../components/ui'
import type { Config, Trial } from '../lib/api'
import { category, counted, duration, number, patient, ranked, status, tally, VERDICT } from '../lib/format'
import { useStore } from '../lib/store'

const FIRST = 10

export function ResultsStep({ config }: { config: Config }) {
  const { results, info, profile, explanations, sentences, seconds, reused, lora, set, go, restart } = useStore()
  const trials = useMemo(() => ranked(results, info?.candidates ?? []), [results, info])
  const [all, setAll] = useState(false)
  const [chosen, setChosen] = useState<string | null>(null) // on a small screen: opens the details
  const open = trials.find((t) => t.id === chosen) ?? trials[0]
  const failed = trials.filter((t) => t.error).length
  const main = profile?.conditions.find((c) => c.role === 'main')?.name
  const shown = all ? trials : trials.slice(0, FIRST)

  if (!open) {
    return (
      <div className="mx-auto max-w-xl pt-24 text-center">
        <h1 className="text-[1.7rem] font-semibold tracking-tight">No trial to check</h1>
        <p className="mt-2 text-ink-2">No trial passes the filters and accepts the patient's age and sex. Try fewer filters or the other trial set.</p>
        <Button className="mt-6" onClick={() => go('check')}>Change filters</Button>
      </div>
    )
  }

  return (
    <div className="pt-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[1.9rem] font-semibold tracking-[-0.025em]">{main ?? 'Matching trials'}</h1>
          <p className="mt-1.5 text-ink-2">
            {profile && patient(profile)}. {number(info!.passed)} {config.sets.find((s) => s.name === set)!.name === 'germany' ? 'recruiting trials in Germany' : 'trials'} searched, the best {trials.length} checked{seconds ? ` in ${duration(seconds)}` : ''}.{reused > 0 && ` ${reused === trials.length ? 'All' : reused} of them were already calculated.`}
          </p>
        </div>
        <div className="flex gap-1">
          <Button kind="quiet" onClick={() => go('check')}>Change search</Button>
          <Button onClick={restart}>New patient</Button>
        </div>
      </div>
      {(failed > 0 || info!.filter === 'words') && (
        <div className="mt-5 space-y-3">
          {failed > 0 && <Notice tone="warn">{failed} {failed === 1 ? 'trial' : 'trials'} could not be checked, mostly because of very long criteria. They are at the end of the list.</Notice>}
          {info!.filter === 'words' && <Notice>The trials were chosen by shared words, because the files for the better filter are missing. See webapp/README.md.</Notice>}
        </div>
      )}

      <div className="mt-7 grid gap-8 lg:grid-cols-[23.5rem_1fr]">
        <div className={clsx(chosen && 'hidden lg:block')}>
          <ol className="space-y-1">
            {shown.map((t, i) => (
              <motion.li key={t.id} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: Math.min(i % FIRST, 12) * 0.035, duration: 0.3, ease: [0.22, 1, 0.36, 1] }}>
                <Row trial={t} rank={i + 1} open={t === open} onOpen={() => { setChosen(t.id); window.scrollTo({ top: 0, behavior: 'smooth' }) }} />
              </motion.li>
            ))}
          </ol>
          {trials.length > FIRST && (
            <Button kind="quiet" className="mt-3 w-full" onClick={() => setAll(!all)}>{all ? `Show the top ${FIRST} only` : `Show all ${trials.length} checked trials`}</Button>
          )}
        </div>

        <div className={clsx('min-w-0', !chosen && 'hidden lg:block')}>
          <Button kind="quiet" className="mb-4 -ml-3 lg:hidden" onClick={() => setChosen(null)}><ArrowLeft className="size-4" aria-hidden /> All trials</Button>
          <motion.div key={open.id} initial={{ opacity: 0, x: 12 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.26, ease: [0.22, 1, 0.36, 1] }}>
            <TrialDetail trial={open} rank={trials.indexOf(open) + 1} of={trials.length} explanation={explanations[open.id]} lora={lora} sentences={sentences} />
          </motion.div>
        </div>
      </div>
    </div>
  )
}

function Row({ trial, rank, open, onOpen }: { trial: Trial; rank: number; open: boolean; onOpen: () => void }) {
  const n = tally(trial)
  const { text, tone } = VERDICT[trial.verdict]
  const { cities = [], countries = [] } = trial.meta
  const place = cities.length ? cities : countries
  return (
    <button type="button" onClick={onOpen} aria-current={open || undefined} className="group relative w-full rounded-xl px-4 py-3.5 text-left">
      {open && <motion.span layoutId="open-trial" transition={{ type: 'spring', stiffness: 420, damping: 38 }} className="absolute inset-0 rounded-xl bg-mist ring-1 ring-sky/70" />}
      <span className={clsx('absolute inset-0 rounded-xl transition-colors', !open && 'group-hover:bg-mist/70')} />
      <span className="relative flex gap-3.5">
        <span className={clsx('w-5 shrink-0 pt-px text-right font-semibold tabular-nums', open ? 'text-brand' : 'text-ink-3')}>{rank}</span>
        <span className="min-w-0 flex-1">
          <span className="line-clamp-2 leading-snug font-medium">{trial.title}</span>
          <span className="mt-2 flex flex-wrap gap-1.5">
            <Tag tone={tone}>{text}</Tag>
            <Tag>{category(trial.meta.category)}</Tag>
            {trial.meta.status && <Tag tone={trial.meta.status === 'RECRUITING' ? 'brand' : 'neutral'}>{status(trial.meta.status)}</Tag>}
          </span>
          <span className="mt-2 flex items-center justify-between gap-3 text-[0.85rem] text-ink-3">
            <span className="flex min-w-0 items-center gap-1"><MapPin className="size-3.5 shrink-0" aria-hidden /><span className="truncate">{place.length ? `${place[0]}${place.length > 1 ? ` and ${place.length - 1} more` : ''}` : 'No place listed'}</span></span>
            {!trial.error && <span className="shrink-0 tabular-nums">{counted('met', n.met)}{n.unmet > 0 && <span className="font-medium text-bad">, {counted('unmet', n.unmet)}</span>}</span>}
          </span>
        </span>
      </span>
    </button>
  )
}
