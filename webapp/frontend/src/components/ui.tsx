import clsx from 'clsx'
import { AlertTriangle, Check, ChevronDown, Info, Search, X } from 'lucide-react'
import { motion } from 'motion/react'
import { Popover } from 'radix-ui'
import { useState, type ButtonHTMLAttributes, type ReactNode } from 'react'
import type { Facet } from '../lib/api'
import { number, type Tone } from '../lib/format'

export function Logo({ className }: { className?: string }) {
  return (
    <span className={clsx('inline-flex items-center gap-2.5', className)}>
      <img src="/favicon.svg" alt="" className="size-8" />
      <span className="text-[1.2rem] font-semibold tracking-[-0.02em]">
        Trial<span className="text-brand">Scout</span>
      </span>
    </span>
  )
}

export function Button({ kind = 'main', className, ...rest }: { kind?: 'main' | 'quiet' } & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      {...rest}
      className={clsx(
        'inline-flex items-center justify-center gap-2 rounded-xl px-5 py-2.5 text-[0.95rem] font-semibold whitespace-nowrap transition active:scale-[0.98] disabled:pointer-events-none disabled:opacity-45',
        kind === 'main' ? 'bg-brand text-white hover:bg-brand-dark' : 'text-ink-2 hover:bg-mist hover:text-ink',
        className,
      )}
    />
  )
}

const TONES: Record<Tone, string> = {
  good: 'bg-good-soft text-good',
  bad: 'bg-bad-soft text-bad',
  neutral: 'bg-mist text-ink-2',
  brand: 'bg-haze text-brand-dark',
}
export function Tag({ tone = 'neutral', children }: { tone?: Tone; children: ReactNode }) {
  return <span className={clsx('inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[0.8rem] font-medium whitespace-nowrap', TONES[tone])}>{children}</span>
}

export function Notice({ tone = 'info', children }: { tone?: 'info' | 'warn' | 'bad'; children: ReactNode }) {
  const Icon = tone === 'info' ? Info : AlertTriangle
  return (
    <motion.div
      role={tone === 'bad' ? 'alert' : 'status'}
      initial={{ opacity: 0, y: -4 }}
      animate={{ opacity: 1, y: 0 }}
      className={clsx('flex gap-2.5 rounded-xl px-4 py-3 text-[0.92rem] leading-snug', {
        'bg-mist text-ink-2': tone === 'info',
        'bg-warn-soft text-warn': tone === 'warn',
        'bg-bad-soft text-bad': tone === 'bad',
      })}
    >
      <Icon className="mt-0.5 size-4 shrink-0" aria-hidden />
      <div>{children}</div>
    </motion.div>
  )
}

/** A switch between a few choices; the marker slides to the chosen one. */
export function Segmented<T extends string>({ id, label, value, options, onChange }: {
  id: string
  label: string
  value: T
  options: { value: T; label: ReactNode; disabled?: boolean; title?: string }[]
  onChange: (value: T) => void
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-xl bg-mist p-1">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          disabled={o.disabled}
          title={o.title}
          onClick={() => onChange(o.value)}
          className={clsx('relative rounded-lg px-3.5 py-1.5 text-[0.9rem] font-medium transition-colors disabled:opacity-40', value === o.value ? 'text-ink' : 'text-ink-3 hover:text-ink')}
        >
          {value === o.value && (
            <motion.span layoutId={`segment-${id}`} transition={{ type: 'spring', stiffness: 500, damping: 40 }} className="absolute inset-0 rounded-lg bg-white shadow-[0_1px_3px_rgb(14_40_65/0.14)]" />
          )}
          <span className="relative">{o.label}</span>
        </button>
      ))}
    </div>
  )
}

export interface Group { title?: string; options: Facet[] }

/** A filter button that opens a searchable list. Several values mean "any of these". */
export function MultiSelect({ label, all, groups, value, onChange, format = (v) => v, footer, disabled }: {
  label: string
  all: string
  groups: Group[]
  value: string[]
  onChange: (value: string[]) => void
  format?: (value: string) => string
  footer?: ReactNode
  disabled?: boolean
}) {
  const [query, setQuery] = useState('')
  const long = groups.reduce((n, g) => n + g.options.length, 0) > 16
  const toggle = (v: string) => onChange(value.includes(v) ? value.filter((x) => x !== v) : [...value, v])
  const shown = groups
    .map((g) => ({ ...g, options: g.options.filter((o) => format(o.value).toLowerCase().includes(query.toLowerCase())) }))
    .filter((g) => g.options.length)
  return (
    <Popover.Root onOpenChange={() => setQuery('')}>
      <div className={clsx('inline-flex items-center rounded-xl border transition-colors', value.length ? 'border-brand bg-haze/40' : 'border-line hover:border-sky', disabled && 'pointer-events-none opacity-45')}>
        <Popover.Trigger disabled={disabled} className="inline-flex items-center gap-2 rounded-xl py-2 pr-3 pl-3.5 text-[0.92rem]">
          <span className="text-ink-3">{label}</span>
          <span className="max-w-52 truncate font-medium">{!value.length ? all : value.length === 1 ? format(value[0]) : `${value.length} selected`}</span>
          {!value.length && <ChevronDown className="size-4 text-ink-3" aria-hidden />}
        </Popover.Trigger>
        {value.length > 0 && (
          <button type="button" aria-label={`Clear ${label.toLowerCase()}`} onClick={() => onChange([])} className="mr-1.5 rounded-md p-1 text-ink-3 hover:bg-haze hover:text-ink">
            <X className="size-3.5" />
          </button>
        )}
      </div>
      <Popover.Portal>
        <Popover.Content align="start" sideOffset={8} collisionPadding={16} asChild>
          <motion.div
            initial={{ opacity: 0, y: -6, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            transition={{ duration: 0.16, ease: 'easeOut' }}
            className="z-50 flex max-h-[min(26rem,var(--radix-popover-content-available-height))] w-80 max-w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-2xl border border-line bg-white shadow-[0_16px_48px_-12px_rgb(14_40_65/0.28)]"
          >
            {long && (
              <label className="flex items-center gap-2 border-b border-line px-4 py-3 text-ink-3">
                <Search className="size-4" aria-hidden />
                <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder={`Search ${label.toLowerCase()}`} className="w-full bg-transparent text-[0.92rem] text-ink outline-none placeholder:text-ink-3" />
              </label>
            )}
            <div className="scroll-quiet min-h-0 overflow-y-auto p-2">
              {shown.map((g, i) => {
                const values = g.options.map((o) => o.value)
                const every = values.every((v) => value.includes(v))
                return (
                  <div key={g.title ?? i} className="mb-1">
                    {g.title && (
                      <div className="flex items-center justify-between px-2.5 pt-2 pb-1 text-[0.82rem]">
                        <span className="font-semibold text-ink-2">{g.title}</span>
                        <button type="button" className="font-medium text-brand hover:underline" onClick={() => onChange(every ? value.filter((v) => !values.includes(v)) : [...new Set([...value, ...values])])}>
                          {every ? 'Clear' : 'Select all'}
                        </button>
                      </div>
                    )}
                    {g.options.map((o) => {
                      const on = value.includes(o.value)
                      return (
                        <button key={o.value} type="button" role="checkbox" aria-checked={on} onClick={() => toggle(o.value)} className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-left text-[0.92rem] hover:bg-mist">
                          <span className={clsx('grid size-4.5 shrink-0 place-items-center rounded-[5px] border transition-colors', on ? 'border-brand bg-brand text-white' : 'border-sky/70')}>
                            {on && <Check className="size-3" strokeWidth={3.5} />}
                          </span>
                          <span className="min-w-0 flex-1">{format(o.value)}</span>
                          <span className="text-[0.82rem] text-ink-3 tabular-nums">{number(o.count)}</span>
                        </button>
                      )
                    })}
                  </div>
                )
              })}
              {!shown.length && <p className="px-2.5 py-3 text-[0.92rem] text-ink-3">Nothing found.</p>}
            </div>
            {footer && <div className="border-t border-line px-4 py-3 text-[0.88rem]">{footer}</div>}
          </motion.div>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}
