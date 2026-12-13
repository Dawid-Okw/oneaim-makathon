import type { SetName, TrialSet } from '../lib/api'
import { date, number } from '../lib/format'
import { useStore } from '../lib/store'
import { Segmented } from './ui'

/** Which trials to search. `only`: the sets a saved run exists for. */
export function SetSwitch({ sets, only, locked }: { sets: TrialSet[]; only?: SetName[]; locked?: boolean }) {
  const { set, useSet } = useStore()
  const current = sets.find((s) => s.name === set)!
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
      <Segmented id="set" label="Trials to search" value={set} onChange={(v) => useSet(v, sets.find((s) => s.name === v)!.top)}
        options={sets.map((s) => {
          const off = (locked && s.name !== set) || (only && !only.includes(s.name))
          return { value: s.name, label: s.label, disabled: off, title: off ? 'No saved run for these trials' : undefined }
        })} />
      <span className="text-[0.9rem] text-ink-3">
        {number(current.total)} trials, {set === 'germany' ? `as of ${date(current.fetched)}` : 'most of them completed'}
      </span>
    </div>
  )
}
