// Hands the microphone's samples to the page. Runs in the browser's audio thread.
class Recorder extends AudioWorkletProcessor {
  process([input]) {
    if (input[0]) this.port.postMessage(input[0].slice())
    return true
  }
}
registerProcessor('recorder', Recorder)
