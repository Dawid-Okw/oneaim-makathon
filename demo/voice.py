"""Dictation: speech to text with Whisper, locally on the Mac (MLX). No audio leaves
the machine. The model (about 1.6 GB) is downloaded once, on first use."""

import io

import numpy as np
import soundfile

MODEL = "mlx-community/whisper-large-v3-turbo"
RATE = 16000  # what Whisper expects
PROMPT = ("Clinical patient note: history, symptoms, diagnosis, MRI, CT, ECG, lesion, "
          "medications, laboratory values, mg, mmHg.")
# Against invented text in silence or noise (Whisper "hallucinations"): no text carried
# from one window to the next (that is what makes it loop), skip silent stretches,
# reject windows whose text repeats itself.
CAREFUL = dict(language="en", condition_on_previous_text=False, word_timestamps=True,
               hallucination_silence_threshold=1.0, compression_ratio_threshold=2.0, no_speech_threshold=0.6)


def trim_silence(audio: np.ndarray, pad: float = 0.3) -> np.ndarray:
    """Cuts the silence before the first and after the last spoken word."""
    size = int(0.03 * RATE)
    n = len(audio) // size
    if n < 3:
        return audio
    rms = np.sqrt((audio[: n * size].reshape(n, size) ** 2).mean(axis=1))
    loud = np.nonzero(rms > max(3 * np.percentile(rms, 20), 0.005))[0]
    if not len(loud):
        return audio[:0]
    start = max(0, loud[0] * size - int(pad * RATE))
    end = min(len(audio), (loud[-1] + 1) * size + int(pad * RATE))
    return audio[start:end]


def drop_repeats(text: str) -> str:
    """Removes a sentence that repeats one of the last three: the sign of a loop."""
    import re

    out = []
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
        key = re.sub(r"\W+", " ", sentence.lower()).strip()
        if key and key in [re.sub(r"\W+", " ", x.lower()).strip() for x in out[-3:]]:
            continue
        out.append(sentence)
    return " ".join(out)


def load(audio_bytes: bytes) -> np.ndarray:
    """Any WAV the browser records (16-bit, float, extensible), as mono 16 kHz float32."""
    audio, rate = soundfile.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE and len(audio):
        n = int(round(len(audio) * RATE / rate))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio


def transcribe(audio_bytes: bytes) -> str:
    import mlx_whisper

    audio = trim_silence(load(audio_bytes))
    if len(audio) < RATE // 2:
        raise ValueError("no speech found in the recording")
    # The prompt with medical words helps Whisper spell them.
    result = mlx_whisper.transcribe(audio, path_or_hf_repo=MODEL, initial_prompt=PROMPT, **CAREFUL)
    return drop_repeats(result["text"])


# --- Live dictation -------------------------------------------------------------------

def frame_to_16k(frame) -> np.ndarray:
    """One WebRTC audio frame (interleaved int16) as mono 16 kHz float32."""
    channels = len(frame.layout.channels)
    audio = frame.to_ndarray().reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768.0
    if frame.sample_rate != RATE:
        n = int(round(len(audio) * RATE / frame.sample_rate))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio


class Live:
    """Rolling transcription. The open audio (at most ~30 s) is transcribed again every
    update, so words cut at a chunk border are fixed on the next pass. Segments that end
    more than KEEP seconds before the end are final: their text is kept and their audio
    dropped, so each pass stays short."""

    KEEP = 4.0

    def __init__(self):
        self.done, self.open, self.text_open = "", np.zeros(0, np.float32), ""
        self.all = []  # every chunk, for one clean pass at the end

    def add(self, audio: np.ndarray) -> None:
        self.open = np.concatenate([self.open, audio])
        self.all.append(audio)

    def update(self) -> str:
        import mlx_whisper

        if len(self.open) < RATE:
            return self.text()
        result = mlx_whisper.transcribe(self.open, path_or_hf_repo=MODEL, language="en",
                                        initial_prompt=(self.done[-200:] or PROMPT), condition_on_previous_text=False,
                                        no_speech_threshold=0.6, compression_ratio_threshold=2.0,
                                        temperature=0.0)  # no slow retries while live; final() is the careful pass
        length = len(self.open) / RATE
        final = [s for s in result["segments"] if s["end"] < length - self.KEEP]
        if final:
            self.done = (self.done + " " + " ".join(s["text"].strip() for s in final)).strip()
            self.open = self.open[int(final[-1]["end"] * RATE):]
            rest = [s for s in result["segments"] if s not in final]
        else:
            rest = result["segments"]
        self.text_open = " ".join(s["text"].strip() for s in rest)
        return self.text()

    def text(self) -> str:
        return drop_repeats(" ".join(x for x in (self.done, self.text_open) if x))

    def final(self) -> str:
        """One pass over the whole recording: the most accurate version."""
        import mlx_whisper

        if not self.all:
            return ""
        audio = trim_silence(np.concatenate(self.all))
        if len(audio) < RATE // 2:
            return self.text()
        result = mlx_whisper.transcribe(audio, path_or_hf_repo=MODEL, initial_prompt=PROMPT, **CAREFUL)
        return drop_repeats(result["text"])
