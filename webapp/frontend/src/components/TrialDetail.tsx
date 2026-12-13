import clsx from 'clsx'
import { Check, CircleHelp, ExternalLink, Mail, Minus, Phone, X } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { Tabs } from 'radix-ui'
import { useState, type ReactNode } from 'react'
import type { Criterion, Trial } from '../lib/api'
import { category, counted, date, number, OUTCOME, outcome, status, tally, VERDICT, type Outcome } from '../lib/format'
import { Notice, Tag } from './ui'

export function TrialDetail({ trial, rank, of, explanation, lora, sentences }: {
  trial: Trial
  rank: number
  of: number
  explanation?: string
  lora: boolean
  sentences: string[]
}) {
  const [tab, setTab] = useState('criteria')
  const { text, tone } = VERDICT[trial.verdict]
  const { meta } = trial
  const conflicts = tally(trial).unmet
  return (
    <article>
      <header>
        <div className="flex flex-wrap gap-1.5">
          <Tag tone={tone}>{text}</Tag>
          <Tag>{category(meta.category)}</Tag>
          {trial.phase && <Tag>{trial.phase}</Tag>}
          <Tag tone={meta.status === 'RECRUITING' ? 'brand' : 'neutral'}>{status(meta.status)}</Tag>
        </div>
        <h2 className="mt-3 text-[1.55rem] leading-tight font-semibold tracking-[-0.02em] text-balance">{trial.title}</h2>
        <a href={`https://clinicaltrials.gov/study/${trial.id}`} target="_blank" rel="noreferrer" className="mt-2 inline-flex items-center gap-1.5 text-[0.95rem] font-medium text-brand hover:underline">
          {trial.id} on ClinicalTrials.gov <ExternalLink className="size-3.5" aria-hidden />
        </a>
      </header>

      <section aria-labelledby="why" className="mt-6 rounded-2xl bg-navy px-6 py-5 text-white sm:px-7">
        <h3 id="why" className="font-semibold">Why it is ranked {rank} of {of}</h3>
        {trial.error ? (
          <p className="mt-2 leading-relaxed text-haze">The model could not check this trial, so it is at the end of the list. Please read its criteria yourself.</p>
        ) : (
          <>
            <p className="mt-2 max-w-[68ch] text-[1.02rem] leading-relaxed text-haze">
              {explanation ?? (lora ? 'The model writes an explanation for the ten best trials only. The answers to the single criteria are below.' : 'This run has no written explanation. The answers to the single criteria are below.')}
            </p>
            {trial.p && <Chances p={trial.p} />}
          </>
        )}
      </section>

      {trial.verdict === 'eligible' && conflicts > 0 && (
        <div className="mt-4">
          <Notice tone="warn">The model rates this trial as likely eligible although it found {counted('unmet', conflicts)} in the criteria below. Please check {conflicts === 1 ? 'it' : 'them'} first.</Notice>
        </div>
      )}

      <Tabs.Root value={tab} onValueChange={setTab} className="mt-7">
        <Tabs.List aria-label="Trial" className="flex gap-6 border-b border-line">
          {[['criteria', 'Criteria'], ['details', 'Trial details']].map(([id, label]) => (
            <Tabs.Trigger key={id} value={id} className={clsx('relative pb-3 font-medium transition-colors', tab === id ? 'text-ink' : 'text-ink-3 hover:text-ink')}>
              {label}
              {tab === id && <motion.span layoutId="tab" className="absolute inset-x-0 -bottom-px h-0.5 rounded-full bg-brand" transition={{ type: 'spring', stiffness: 500, damping: 40 }} />}
            </Tabs.Trigger>
          ))}
        </Tabs.List>
        <Tabs.Content value="criteria" className="pt-5"><Criteria trial={trial} sentences={sentences} /></Tabs.Content>
        <Tabs.Content value="details" className="pt-5"><Details trial={trial} /></Tabs.Content>
      </Tabs.Root>
    </article>
  )
}

/** The three chances that decide the place in the list. */
function Chances({ p }: { p: [number, number, number] }) {
  const parts = [
    { name: 'Eligible', value: p[2], color: 'bg-[#7cc95e]' },
    { name: 'Excluded by a criterion', value: p[1], color: 'bg-[#c9b6ff]' },
    { name: 'Not relevant', value: p[0], color: 'bg-[#56708d]' },
  ]
  return (
    <div className="mt-5">
      <p className="text-[0.88rem] text-sky">The model's estimate, which decides the order</p>
      <div className="mt-2 flex h-2 gap-0.5 overflow-hidden rounded-full" aria-hidden>
        {parts.map((x, i) => (
          <motion.div key={x.name} className={x.color} initial={{ width: 0 }} animate={{ width: `${x.value * 100}%` }} transition={{ delay: 0.1 + i * 0.06, duration: 0.6, ease: [0.22, 1, 0.36, 1] }} />
        ))}
      </div>
      <dl className="mt-2.5 flex flex-wrap gap-x-6 gap-y-1 text-[0.9rem]">
        {parts.map((x) => (
          <div key={x.name} className="flex items-center gap-2">
            <span className={clsx('size-2 rounded-full', x.color)} aria-hidden />
            <dt className="text-haze">{x.name}</dt>
            <dd className="font-semibold tabular-nums">{Math.round(x.value * 100)}%</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

const ICON = { met: Check, unmet: X, unclear: CircleHelp, na: Minus }
const COLOR: Record<Outcome, string> = { met: 'bg-good-soft text-good', unmet: 'bg-bad-soft text-bad', unclear: 'bg-warn-soft text-warn', na: 'bg-mist text-ink-3' }

function Criteria({ trial, sentences }: { trial: Trial; sentences: string[] }) {
  const [only, setOnly] = useState<Outcome | null>(null)
  const n = tally(trial)
  const groups = [
    { title: 'Inclusion criteria', items: trial.criteria.inclusion },
    { title: 'Exclusion criteria', items: trial.criteria.exclusion },
  ]
  return (
    <>
      {!trial.error && (
        <div className="flex flex-wrap gap-2" role="group" aria-label="Show only">
          {(['unmet', 'unclear', 'met', 'na'] as Outcome[]).filter((o) => n[o]).map((o) => {
            const Icon = ICON[o]
            return (
              <button key={o} type="button" aria-pressed={only === o} onClick={() => setOnly(only === o ? null : o)}
                className={clsx('inline-flex items-center gap-2 rounded-lg py-1.5 pr-3 pl-2 text-[0.92rem] font-medium transition', COLOR[o], only && only !== o && 'opacity-45', only === o && 'ring-2 ring-current')}>
                <Icon className="size-4" strokeWidth={2.5} aria-hidden /> {counted(o, n[o])}
              </button>
            )
          })}
        </div>
      )}
      {groups.map((g) => {
        const items = g.items.filter((c) => !only || outcome(c) === only)
        if (!items.length && only) return null
        return (
          <section key={g.title} className="mt-7">
            <h4 className="font-semibold">{g.title}</h4>
            {!g.items.length && <p className="mt-2 text-ink-3">None listed.</p>}
            <ul className="mt-1 divide-y divide-line">
              <AnimatePresence initial={false} mode="popLayout">
                {items.map((c, i) => <Item key={`${i}-${c.text.slice(0, 40)}`} criterion={c} sentences={sentences} checked={!trial.error} />)}
              </AnimatePresence>
            </ul>
          </section>
        )
      })}
    </>
  )
}

function Item({ criterion: c, sentences, checked }: { criterion: Criterion; sentences: string[]; checked: boolean }) {
  const o = outcome(c)
  const Icon = ICON[o]
  // The last sentence is the pipeline's own assumption that the patient agrees to take part.
  const quotes = [...new Set(c.sentences)].filter((i) => i >= 0 && i < sentences.length - 1).map((i) => sentences[i])
  const assumed = c.sentences.includes(sentences.length - 1)
  return (
    <motion.li layout="position" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.18 }} className="flex gap-4 py-4">
      {checked && <span title={OUTCOME[o]} className={clsx('mt-0.5 grid size-6 shrink-0 place-items-center rounded-full', COLOR[o])}><Icon className="size-3.5" strokeWidth={3} aria-hidden /></span>}
      <div className="min-w-0 max-w-[74ch] flex-1">
        {checked && <span className="sr-only">{OUTCOME[o]}: </span>}
        <p className="leading-relaxed font-medium break-words whitespace-pre-line">{c.text}</p>
        {c.reason && <p className="mt-1.5 leading-relaxed text-ink-2">{c.reason}</p>}
        {checked && !c.label && <p className="mt-1.5 text-ink-3">The model gave no answer to this criterion.</p>}
        {quotes.map((q) => <blockquote key={q} className="mt-2 rounded-lg bg-mist px-3 py-2 text-[0.92rem] leading-relaxed text-ink-2">{q}</blockquote>)}
        {assumed && <p className="mt-2 text-[0.88rem] text-ink-3">Assumes that the patient consents and follows the study plan.</p>}
      </div>
    </motion.li>
  )
}

function Details({ trial }: { trial: Trial }) {
  const { meta } = trial
  const sites = [...(meta.sites ?? [])].sort((a, b) => Number(b.status === 'RECRUITING') - Number(a.status === 'RECRUITING') || (a.city ?? '').localeCompare(b.city ?? ''))
  const contacts = (meta.contacts ?? []).filter((c) => c.phone || c.email)
  const ages = meta.min_age || meta.max_age ? [meta.min_age ?? 'No lower limit', meta.max_age ?? 'no upper limit'].join(' to ') : null
  return (
    <div className="space-y-8">
      <Block title="Summary"><Summary text={trial.summary} /></Block>
      <dl className="grid gap-x-8 gap-y-4 sm:grid-cols-2">
        <Fact name="Conditions">{trial.diseases.join(', ')}</Fact>
        <Fact name="Treatment or method">{trial.drugs.join(', ')}</Fact>
        <Fact name="Category">{meta.category}</Fact>
        <Fact name="Sponsor">{meta.sponsor}</Fact>
        <Fact name="Planned participants">{trial.enrollment && number(Number(trial.enrollment))}</Fact>
        {ages && <Fact name="Age">{ages}</Fact>}
        <Fact name="Start">{date(meta.start)}</Fact>
        <Fact name="Last update in the registry">{date(meta.updated)}</Fact>
        {!meta.sites && <Fact name="Countries">{meta.countries?.join(', ')}</Fact>}
        {trial.label && <Fact name="Expert label in the research dataset">{{ eligible: 'Eligible', excluded: 'Excluded', irrelevant: 'Not relevant' }[trial.label]}</Fact>}
      </dl>
      {!!meta.outcomes?.length && <Block title="What the study measures"><ul className="list-disc space-y-1 pl-5 text-ink-2">{meta.outcomes.map((o) => <li key={o}>{o}</li>)}</ul></Block>}
      {meta.sites && (
        <Block title="Contact">
          {contacts.length ? (
            <ul className="space-y-3">
              {contacts.map((c) => (
                <li key={`${c.name}${c.email}${c.phone}`}>
                  <p className="font-medium">{c.name}</p>
                  <p className="mt-0.5 flex flex-wrap gap-x-5 gap-y-1 text-[0.95rem] text-brand">
                    {c.email && <a className="inline-flex items-center gap-1.5 hover:underline" href={`mailto:${c.email}?subject=${trial.id}`}><Mail className="size-3.5" aria-hidden />{c.email}</a>}
                    {c.phone && <a className="inline-flex items-center gap-1.5 hover:underline" href={`tel:${c.phone.replace(/[^\d+]/g, '')}`}><Phone className="size-3.5" aria-hidden />{c.phone}</a>}
                  </p>
                </li>
              ))}
            </ul>
          ) : <Notice>No central contact is listed. The contacts of the single sites are on ClinicalTrials.gov.</Notice>}
        </Block>
      )}
      {!!sites.length && (
        <Block title={`Sites in Germany (${sites.length})`}>
          <ul className="grid gap-x-8 sm:grid-cols-2">
            {sites.map((s, i) => (
              <li key={i} className="flex items-baseline justify-between gap-3 border-b border-line py-2 text-[0.95rem]">
                <span className="min-w-0"><span className="font-medium">{s.city}</span> <span className="text-ink-3">{s.facility}</span></span>
                {s.status && <span className={clsx('shrink-0 text-[0.85rem]', s.status === 'RECRUITING' ? 'text-good' : 'text-ink-3')}>{status(s.status)}</span>}
              </li>
            ))}
          </ul>
        </Block>
      )}
    </div>
  )
}

function Summary({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  const long = text.length > 700
  return (
    <>
      {/* "~" marks a line break in the dataset */}
      <p className={clsx('max-w-[74ch] leading-relaxed whitespace-pre-line text-ink-2', long && !open && 'line-clamp-6')}>{text.replaceAll('~', '\n')}</p>
      {long && <button type="button" className="mt-1.5 text-[0.95rem] font-medium text-brand hover:underline" onClick={() => setOpen(!open)}>{open ? 'Show less' : 'Show all'}</button>}
    </>
  )
}

const Block = ({ title, children }: { title: string; children: ReactNode }) => (
  <section><h4 className="mb-2 font-semibold">{title}</h4>{children}</section>
)
const Fact = ({ name, children }: { name: string; children?: ReactNode }) => (
  <div><dt className="text-[0.88rem] text-ink-3">{name}</dt><dd className="mt-0.5">{children || 'Not listed'}</dd></div>
)
