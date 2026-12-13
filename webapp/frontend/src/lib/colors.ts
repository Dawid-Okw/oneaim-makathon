import type { Profile } from './api'

/** soft: behind dark text. strong: behind white text, for the detail pointed at. */
export interface Color { soft: string; strong: string }

const AGE: Color = { soft: '#bfeeea', strong: '#0b7285' }
const SEX: Color = { soft: '#ffd6e6', strong: '#b8255f' }
const MAIN: Color = { soft: '#cad9ff', strong: '#2f5bd0' }
// Neighbors differ clearly, because conditions are often listed in the order of the note.
const OTHERS: Color[] = [
  { soft: '#ffe5a8', strong: '#8f5500' },
  { soft: '#e3d6ff', strong: '#6d3fd1' },
  { soft: '#cdefc4', strong: '#2f7a17' },
  { soft: '#ffd8c2', strong: '#b0400e' },
  { soft: '#f5d3f7', strong: '#97309f' },
  { soft: '#e3eba6', strong: '#5c6700' },
  { soft: '#c3eafb', strong: '#0a678c' },
  { soft: '#ffd0cc', strong: '#b3372b' },
  { soft: '#d3dce7', strong: '#465a70' },
]

/** One color per detail that is quoted from the note. Taken from the profile as it was read, so
 *  that removing a condition does not change the colors of the others. */
export function colorsOf(original: Profile): Map<string, Color> {
  const colors = new Map<string, Color>()
  if (original.age.evidence.length) colors.set('age', AGE)
  if (original.sex.evidence.length) colors.set('sex', SEX)
  let n = 0
  for (const c of original.conditions) {
    if (c.evidence.length) colors.set(c.role === 'main' ? 'main' : c.name, c.role === 'main' ? MAIN : OTHERS[n++ % OTHERS.length])
  }
  return colors
}
