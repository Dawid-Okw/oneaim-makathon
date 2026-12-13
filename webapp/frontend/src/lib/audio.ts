/** Joins the recorded pieces and converts them to another sample rate. Each new sample is the
 *  average of the old ones it covers, which also removes most of what the lower rate cannot hold. */
export function resample(chunks: Float32Array[], from: number, to: number): Float32Array<ArrayBuffer> {
  const all = new Float32Array(chunks.reduce((n, c) => n + c.length, 0))
  let at = 0
  for (const c of chunks) {
    all.set(c, at)
    at += c.length
  }
  if (from === to) return all
  const step = from / to
  const out = new Float32Array(Math.floor(all.length / step))
  for (let i = 0; i < out.length; i++) {
    const start = Math.floor(i * step)
    const end = Math.max(start + 1, Math.min(all.length, Math.floor((i + 1) * step)))
    let total = 0
    for (let j = start; j < end; j++) total += all[j]
    out[i] = total / (end - start)
  }
  return out
}
