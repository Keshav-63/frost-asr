// frost-capture.worklet.js — Frost-ASR microphone capture (AudioWorklet).
//
// Replaces createScriptProcessor(4096) + onaudioprocess on the main thread.
// Runs on the real-time audio thread, which the browser schedules by
// render quantum: process() is called once per 128 frames
// (8 ms at 16 kHz, 2.67 ms at 48 kHz). This processor only accumulates
// those quanta and computes the peak, so the main thread is touched at
// most once per batch instead of once per 4096-sample buffer.
//
// Protocol (this.port, all messages are plain objects):
//   in : {type:'flush'}                       -> emit any partial batch, then ack
//   out: {type:'batch', samples, peak, seq, sr[, final:true]}
//        samples = Float32Array, transferred (not copied) on the main side
//        peak    = max |sample| over this batch (raw, pre-gain; the main
//                  thread still applies BROWSER_GAIN in floatToInt16)
//        seq     = monotonically increasing batch counter
//        sr      = AudioContext sampleRate of this worklet's context
//   out: {type:'flushed', seq, sr}            -> ack, sent AFTER the final
//        batch (if any) on this ordered port, so by the time the main
//        thread sees 'flushed' the partial batch is already queued there.
//
// Config (AudioWorkletNode processorOptions):
//   batchSize        samples per batch, clamped to [128, 8192], default 1024.
//                    The host page passes 1024 at 16 kHz (= 64 ms); at a
//                    higher ctx rate it scales by duration (3072 at 48 kHz)
//                    so the POST cadence stays ~64 ms. Deliberately NOT a
//                    duration/sample-rate conversion done here.
//   targetSampleRate recorded for diagnostics only (default 16000). This
//                    processor does NOT resample: the server already does a
//                    quality polyphase resample to 16 kHz (server.py
//                    resample_to_16k) whenever sr != 16000, and it skips it
//                    entirely when the context really is 16 kHz. Resampling
//                    here too would either duplicate that work or degrade
//                    it with a naive decimator.
//
// Flush-tail semantics: stopLive() posts {type:'flush'} and waits for the
// 'flushed' ack before disconnecting, then drains the existing sendChain
// to /api/stop. Without it, up to batchSize-1 samples (1023 = 63.9 ms at
// 16 kHz) sitting in this accumulator would be dropped on stop. The
// legacy path has no equivalent: its carry[] is drained every callback
// (4096 >= its 2048 floor), but samples still queued in the browser
// between the last onaudioprocess and disconnect are never delivered.

class FrostCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    const requested = Number(opts.batchSize) || 1024;
    this.batchSize = Math.max(128, Math.min(8192, Math.round(requested)));
    this.targetSampleRate = Number(opts.targetSampleRate) || 16000;
    this.buffer = new Float32Array(this.batchSize);
    this.filled = 0;
    this.peak = 0;
    this.seq = 0;
    this.warnedChannel = false;
    this.port.onmessage = (e) => {
      // Port messages and process() are serialized on the audio thread,
      // so flush() can never interleave with a half-copied quantum.
      if (e.data && e.data.type === 'flush') this.flush();
    };
  }

  flush() {
    if (this.filled > 0) {
      const samples = this.buffer.slice(0, this.filled); // one small copy, tail only
      this.port.postMessage(
        {type: 'batch', samples, peak: this.peak, seq: this.seq++, sr: sampleRate, final: true},
        [samples.buffer]);
      this.filled = 0;
      this.peak = 0;
      // this.buffer kept: the slice was a copy, nothing was transferred away.
    }
    this.port.postMessage({type: 'flushed', seq: this.seq, sr: sampleRate});
  }

  process(inputs) {
    const chList = inputs && inputs[0];
    const ch0 = chList && chList[0];
    if (!ch0 || !ch0.length) return true; // disconnected/silent input
    const nCh = chList.length;
    const nFrames = ch0.length;
    let mono = ch0;
    if (nCh >= 2 && chList[1] && chList[1].length === nFrames) {
      let s0 = 0;
      let s1 = 0;
      let dot = 0;
      const ch1 = chList[1];
      for (let i = 0; i < nFrames; i++) {
        const a = ch0[i];
        const b = ch1[i];
        s0 += a * a;
        s1 += b * b;
        dot += a * b;
      }
      const r0 = Math.sqrt(s0 / nFrames);
      const r1 = Math.sqrt(s1 / nFrames);
      const maxR = r0 > r1 ? r0 : r1;
      if (maxR > 0) {
        const minR = r0 < r1 ? r0 : r1;
        const best = r0 >= r1 ? ch0 : ch1;
        const bestIdx = r0 >= r1 ? 0 : 1;
        if (minR < 1e-3 * maxR) {
          mono = best;
          if (!this.warnedChannel) {
            this.warnedChannel = true;
            this.port.postMessage({
              type: 'channel_warning',
              warning: `stereo channel ${1 - bestIdx} near-silent; kept channel ${bestIdx}`,
            });
          }
        } else {
          const corr = dot / (r0 * r1 * nFrames);
          if (corr <= -0.2) {
            mono = best;
            if (!this.warnedChannel) {
              this.warnedChannel = true;
              this.port.postMessage({
                type: 'channel_warning',
                warning: `stereo anti-phase detected (corr=${corr.toFixed(3)}); kept channel ${bestIdx}`,
              });
            }
          } else {
            const mixed = new Float32Array(nFrames);
            for (let i = 0; i < nFrames; i++) mixed[i] = 0.5 * (ch0[i] + ch1[i]);
            mono = mixed;
          }
        }
      }
    }
    let off = 0;
    while (off < nFrames) {
      const take = Math.min(nFrames - off, this.batchSize - this.filled);
      // Single pass: copy + peak. One 128-sample quantum at a time, no
      // allocation except when a batch fills (then the old buffer is
      // transferred away and replaced). At any sane rate this is a few
      // hundred ns of work against a 2.7-8 ms quantum budget.
      for (let i = 0; i < take; i++) {
        const v = mono[off + i];
        this.buffer[this.filled + i] = v;
        const a = v < 0 ? -v : v;
        if (a > this.peak) this.peak = a;
      }
      this.filled += take;
      off += take;
      if (this.filled === this.batchSize) {
        const samples = this.buffer;
        this.buffer = new Float32Array(this.batchSize);
        this.filled = 0;
        const peak = this.peak;
        this.peak = 0;
        this.port.postMessage(
          {type: 'batch', samples, peak, seq: this.seq++, sr: sampleRate},
          [samples.buffer]);
      }
    }
    return true;
  }
}

registerProcessor('frost-capture', FrostCaptureProcessor);
