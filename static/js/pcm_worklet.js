class PCM16DownsampleProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetSampleRate = (options.processorOptions && options.processorOptions.targetSampleRate) || 16000;
    this.frameSize = (options.processorOptions && options.processorOptions.frameSize) || 480; // 30ms @ 16kHz
    this.ratio = sampleRate / this.targetSampleRate;
    this.inputAccumulator = [];
    this.outputFrame = new Int16Array(this.frameSize);
    this.outputOffset = 0;
    this.sumSq = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0]) {
      return true;
    }

    const channelData = input[0];
    for (let i = 0; i < channelData.length; i++) {
      this.inputAccumulator.push(channelData[i]);
    }

    // Linear interpolation resampler from native hardware sampleRate -> 16kHz
    while (this.inputAccumulator.length >= this.ratio + 1) {
      const idx = Math.floor(this.ratio);
      const frac = this.ratio - idx;
      const s0 = this.inputAccumulator[0];
      const s1 = this.inputAccumulator[1];
      const interpolated = s0 + frac * (s1 - s0);
      const clamped = Math.max(-1, Math.min(1, interpolated));

      this.outputFrame[this.outputOffset++] = clamped < 0 ? clamped * 32768 : clamped * 32767;
      this.sumSq += clamped * clamped;

      // Advance fractional read pointer
      const step = Math.floor(this.ratio);
      this.inputAccumulator.splice(0, Math.max(1, step));

      if (this.outputOffset >= this.frameSize) {
        const rms = Math.sqrt(this.sumSq / this.frameSize);
        const transferable = this.outputFrame.buffer.slice(0);
        this.port.postMessage({ pcmBuffer: transferable, rms }, [transferable]);

        this.outputOffset = 0;
        this.sumSq = 0;
      }
    }

    return true;
  }
}

registerProcessor("pcm16-downsample-processor", PCM16DownsampleProcessor);