import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { Check, LoaderCircle } from 'lucide-react'
import { AnimatePresence, motion, MotionConfig } from 'motion/react'
import { useEffect } from 'react'
import { Button, Logo, Notice, Segmented } from './components/ui'
import { api } from './lib/api'
import { useStore, type Step } from './lib/store'
import { CheckStep } from './steps/CheckStep'
import { NoteStep } from './steps/NoteStep'
import { ResultsStep } from './steps/ResultsStep'
import { SearchStep } from './steps/SearchStep'

const STEPS: { id: Step; label: string }[] = [
  { id: 'note', label: 'Patient note' },
  { id: 'check', label: 'Check profile' },
  { id: 'search', label: 'Match trials' },
  { id: 'results', label: 'Results' },
]

export function App() {
  const step = useStore((s) => s.step)
  const config = useQuery({ queryKey: ['config'], queryFn: api.config })
  useEffect(() => {
    window.scrollTo({ top: 0 }) // in braces: newer browsers return a promise, which is no cleanup function
  }, [step])

  return (
    <MotionConfig reducedMotion="user">
      <div className="flex min-h-dvh flex-col">
        <Header />
        <main className="mx-auto w-full max-w-[86rem] flex-1 px-5 pb-12 sm:px-8">
          {config.isError ? (
            <div className="mx-auto max-w-xl space-y-4 pt-24">
              <Notice tone="bad">{config.error.message}</Notice>
              <Button onClick={() => config.refetch()}>Try again</Button>
            </div>
          ) : !config.data ? (
            <p className="flex items-center justify-center gap-2.5 pt-40 text-ink-3" role="status">
              <LoaderCircle className="size-5 animate-spin" aria-hidden /> Loading the trials. After a start, this takes about a minute.
            </p>
          ) : (
            <AnimatePresence mode="wait">
              <motion.div key={step} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }} transition={{ duration: 0.26, ease: [0.22, 1, 0.36, 1] }}>
                {step === 'note' && <NoteStep config={config.data} />}
                {step === 'check' && <CheckStep config={config.data} />}
                {step === 'search' && <SearchStep />}
                {step === 'results' && <ResultsStep config={config.data} />}
              </motion.div>
            </AnimatePresence>
          )}
        </main>
        <footer className="border-t border-line px-5 py-4 text-center text-[0.84rem] text-ink-3">
          TrialScout supports the search for trials. The study team confirms whether a patient can take part.
        </footer>
      </div>
    </MotionConfig>
  )
}

function Header() {
  const { step, saved, recorded, profile, seconds, results, busy, useSaved, restart, go } = useStore()
  const at = STEPS.findIndex((s) => s.id === step)
  // Going back never loses anything; a running search has its own stop button.
  const open = (id: Step) =>
    step !== 'search' && !busy && (id === 'note' || (id === 'check' && !!profile) || (id === 'results' && results.length > 0 && seconds !== null))
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-white/90 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-[86rem] items-center justify-between gap-4 px-5 sm:px-8">
        <button type="button" onClick={restart} aria-label="TrialScout, start with a new patient" className="rounded-lg">
          <Logo />
        </button>
        <nav aria-label="Steps" className="hidden lg:block">
          <ol className="flex items-center">
            {STEPS.map((s, i) => (
              <li key={s.id} className="flex items-center">
                {i > 0 && <span className={clsx('mx-1 h-px w-7 transition-colors duration-500', i <= at ? 'bg-brand' : 'bg-line')} />}
                <button type="button" disabled={!open(s.id) || s.id === step} aria-current={s.id === step ? 'step' : undefined} onClick={() => go(s.id)}
                  className={clsx('flex items-center gap-2 rounded-lg px-2 py-1 text-[0.9rem] transition-colors', s.id === step ? 'font-semibold text-ink' : i < at ? 'text-ink-2 enabled:hover:text-brand' : 'text-ink-3')}>
                  <span className={clsx('grid size-5.5 place-items-center rounded-full text-[0.75rem] font-semibold transition-colors duration-500', i < at ? 'bg-haze text-brand' : i === at ? 'bg-brand text-white' : 'bg-mist text-ink-3')}>
                    {i < at ? <Check className="size-3" strokeWidth={3.5} /> : i + 1}
                  </span>
                  {s.label}
                </button>
              </li>
            ))}
          </ol>
        </nav>
        {step === 'note' ? (
          <div className="flex items-center gap-3">
            {!saved && <ServerPill />}
            <Segmented id="mode" label="Mode" value={saved ? 'saved' : 'live'} onChange={(v) => useSaved(v === 'saved')}
              options={[{ value: 'live', label: 'Live' }, { value: 'saved', label: 'Saved run' }]} />
          </div>
        ) : (
          <span className="text-right text-[0.88rem] text-ink-3">{saved ? `Saved run${recorded ? ` from ${new Date(recorded).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })}` : ''}` : 'Live'}</span>
        )}
      </div>
    </header>
  )
}

function ServerPill() {
  const { server, busy, connect } = useStore()
  const starting = busy === 'starting'
  const text = starting ? 'Starting model server' : { unknown: 'Connect model server', ready: 'Model server ready', starting: 'Connect model server', unauthorized: 'Access key rejected', offline: 'Model server offline' }[server]
  const dot = starting ? 'bg-violet animate-pulse' : server === 'ready' ? 'bg-good' : server === 'unauthorized' || server === 'offline' ? 'bg-bad' : 'bg-sky'
  return (
    <button type="button" disabled={!!busy || server === 'ready'} onClick={() => connect()} title="The server sleeps when nobody uses it and needs about a minute to start."
      className="hidden items-center gap-2 rounded-lg px-2.5 py-1.5 text-[0.88rem] text-ink-2 enabled:hover:bg-mist sm:flex">
      <span className={clsx('size-2 rounded-full', dot)} /> {text}
    </button>
  )
}
