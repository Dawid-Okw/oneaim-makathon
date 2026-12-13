import clsx from 'clsx'
import { LoaderCircle, Mic, Square } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import { resample } from '../lib/audio'

const RATE = 16000 // what Whisper expects
const EVERY = 1500 // ms between two updates of the text

/** Records the microphone and sends it to the backend on this computer, which transcribes it. */
export function Dictation({ onText, before }: { onText: (text: string) => void; before: string }) {
  const [state, setState] = useState<'off' | 'on' | 'finishing'>('off')
  const [problem, setProblem] = useState('')
  const stopRef = useRef<(() => Promise<void>) | null>(null)
  useEffect(() => () => void stopRef.current?.(), [])

  async function start() {
    setProblem('')
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } })
    } catch {
      return setProblem('The microphone is blocked.')
    }
    const audio = new AudioContext()
    const off = () => {
      stream.getTracks().forEach((t) => t.stop())
      void audio.close()
    }
    try {
      const { id } = await api.dictationStart()
      await audio.audioWorklet.addModule('/recorder.js')
      const node = new AudioWorkletNode(audio, 'recorder')
      audio.createMediaStreamSource(stream).connect(node)
      let chunks: Float32Array[] = []
      node.port.onmessage = (e) => chunks.push(e.data)

      const show = (text: string) => onText([before.trim(), text].filter(Boolean).join(' '))
      const send = async () => {
        const part = chunks
        chunks = []
        if (part.length) show((await api.dictationAudio(id, resample(part, audio.sampleRate, RATE))).text)
      }
      let running = true
      const loop = (async () => {
        while (running) {
          await new Promise((done) => setTimeout(done, EVERY))
          if (running) await send()
        }
      })().catch((e: Error) => setProblem(e.message))

      stopRef.current = async () => {
        stopRef.current = null
        running = false
        off()
        setState('finishing')
        try {
          await loop
          await send()
          show((await api.dictationStop(id)).text)
        } catch (e) {
          setProblem((e as Error).message)
        }
        setState('off')
      }
      setState('on')
    } catch (e) {
      off()
      setProblem((e as Error).message)
    }
  }

  return (
    <div className="flex items-center gap-2">
      {problem && <span role="alert" className="text-[0.86rem] text-bad">{problem}</span>}
      <button type="button" disabled={state === 'finishing'} onClick={() => (state === 'on' ? stopRef.current?.() : start())}
        className={clsx('inline-flex items-center gap-2 rounded-xl px-3.5 py-2.5 text-[0.95rem] font-medium transition-colors', state === 'on' ? 'bg-lilac text-violet' : 'text-ink-2 hover:bg-mist')}>
        {state === 'finishing' ? <LoaderCircle className="size-4 animate-spin" aria-hidden /> : state === 'on' ? <Square className="size-3.5 fill-current" aria-hidden /> : <Mic className="size-4" aria-hidden />}
        {state === 'finishing' ? 'Finishing' : state === 'on' ? 'Stop' : 'Dictate'}
      </button>
    </div>
  )
}
