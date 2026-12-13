import clsx from 'clsx'
import { Check, LoaderCircle, Minus, X } from 'lucide-react'
import { motion } from 'motion/react'
import { useEffect } from 'react'
import { Button } from '../components/ui'
import { number, patient } from '../lib/format'
import { useStore } from '../lib/store'
import type { Verdict } from '../lib/api'

const EXPLAINED = 10 // the backend explains the ten best trials

export function SearchStep() {
  const { info, waiting, checked, results, explanations, lora, seconds, profile, stop, go } = useStore()
  const n = info?.candidates.length ?? 0
  const verdicts = new Map(results.map((r) => [r.id, r.verdict]))
  const written = Object.keys(explanations).length
  const finished = seconds !== null
  // Saved runs from before the LoRA check and rank a trial in one step.
  const matched = Math.max(checked.size, results.length)
  const phases = [
    { name: 'Filter', text: info ? `${number(info.total)} trials put in order` : 'Comparing all trials with the profile', done: info ? 1 : 0, busy: !info },
    { name: 'Match', text: waiting ? 'Starting the model server, about a minute' : n ? `${matched} of ${n} trials checked` : 'Inclusion and exclusion criteria', done: n ? matched / n : 0, busy: !!info && matched < n },
    { name: 'Rank', text: results.length ? `${results.length} of ${n} trials rated` : 'Likely eligible first', done: n ? results.length / n : 0, busy: matched >= n && n > 0 && results.length < n },
    { name: 'Explain', text: written ? `${written} of ${Math.min(EXPLAINED, n)} explanations` : `Reasons for the top ${EXPLAINED}`, done: finished ? 1 : n ? written / Math.min(EXPLAINED, n) : 0, busy: lora && n > 0 && results.length >= n && !finished },
  ]

  useEffect(() => {
    if (!finished) return
    const timer = setTimeout(() => go('results'), 650)
    return () => clearTimeout(timer)
  }, [finished, go])

  const main = profile?.conditions.find((c) => c.role === 'main')?.name
  return (
    <div className="pt-10">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[1.9rem] font-semibold tracking-[-0.025em]">Matching trials</h1>
          <p className="mt-1.5 text-ink-2">{profile && patient(profile)}{main && `, ${main}`}</p>
        </div>
        <Button kind="quiet" onClick={stop} disabled={finished}>Stop search</Button>
      </div>

      <ol className="mt-8 grid gap-x-6 gap-y-5 sm:grid-cols-2 lg:grid-cols-4">
        {phases.map((p) => (
          <li key={p.name}>
            <div className="h-1.5 overflow-hidden rounded-full bg-haze">
              {p.name === 'Filter' && p.busy ? (
                <motion.div key="waiting" className="h-full w-1/3 rounded-full bg-brand" animate={{ x: ['-100%', '300%'] }} transition={{ duration: 1.5, repeat: Infinity, ease: 'easeInOut' }} />
              ) : (
                <motion.div key="done" className="h-full origin-left rounded-full bg-brand" initial={{ scaleX: 0 }} animate={{ scaleX: p.done }} transition={{ type: 'spring', stiffness: 90, damping: 22 }} />
              )}
            </div>
            <p className="mt-3 flex items-center gap-2 font-semibold">
              {p.name}
              {p.busy && <LoaderCircle className="size-3.5 animate-spin text-brand" aria-hidden />}
              {p.done >= 1 && <Check className="size-4 text-brand" strokeWidth={3} aria-hidden />}
            </p>
            <p className="text-[0.92rem] text-ink-3 tabular-nums">{p.text}</p>
          </li>
        ))}
      </ol>
      <p className="sr-only" role="status">{phases.find((p) => p.busy)?.text}</p>

      <ul className="mt-10 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
        {info?.candidates.map((c, i) => {
          const verdict = verdicts.get(c.id)
          const done = verdict || checked.has(c.id)
          return (
            <motion.li key={c.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: Math.min(i * 0.012, 0.6), duration: 0.25 }}
              className={clsx('flex items-center gap-3 rounded-xl px-3.5 py-2.5 transition-colors duration-500', done ? 'bg-mist' : 'bg-white ring-1 ring-line ring-inset')}>
              <State verdict={verdict} done={!!done} />
              <span className={clsx('truncate text-[0.92rem] transition-colors duration-500', done ? 'text-ink' : 'text-ink-3')} title={c.title}>{c.title}</span>
            </motion.li>
          )
        })}
      </ul>
    </div>
  )
}

function State({ verdict, done }: { verdict?: Verdict; done: boolean }) {
  const Icon = verdict === 'eligible' ? Check : verdict === 'excluded' ? X : verdict ? Minus : null
  return (
    <span className={clsx('grid size-5 shrink-0 place-items-center rounded-full transition-colors duration-500',
      verdict === 'eligible' ? 'bg-good text-white' : verdict === 'excluded' ? 'bg-bad-soft text-bad' : verdict ? 'bg-haze text-ink-3' : done ? 'bg-sky' : 'bg-haze')}>
      {Icon && <motion.span initial={{ scale: 0 }} animate={{ scale: 1 }} transition={{ type: 'spring', stiffness: 500, damping: 24 }}><Icon className="size-3" strokeWidth={3.5} aria-hidden /></motion.span>}
    </span>
  )
}
