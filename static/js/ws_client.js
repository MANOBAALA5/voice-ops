export class VoiceOpsWSClient {
  constructor({ onEvent, onAudioLevel }) {
    this.onEvent = onEvent;
    this.onAudioLevel = onAudioLevel;
    this.ws = null;
    this.audioCtx = null;
    this.micStream = null;
    this.processor = null;
    this.audioQueue = [];
    this.currentAudio = null;
    this.isPlaying = false;
  }

  connect(sessionId, customerId) {
    this.disconnect();
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const url = `${proto}://${window.location.host}/ws/call/${encodeURIComponent(sessionId)}?customer_id=${encodeURIComponent(customerId)}`;
    this.ws = new WebSocket(url);
    this.ws.binaryType = "arraybuffer";

    this.ws.onopen = () => this.onEvent({ event: "WS_CONNECTED" });
    this.ws.onclose = () => this.onEvent({ event: "WS_DISCONNECTED" });
    this.ws.onerror = () => this.onEvent({ event: "WS_ERROR" });

    this.ws.onmessage = (evt) => {
      if (typeof evt.data === "string") {
        const payload = JSON.parse(evt.data);
        if (payload.event === "BARGE_IN_CLEAR") {
          this.flushPlaybackQueue();
        }
        this.onEvent(payload);
      } else if (evt.data instanceof ArrayBuffer) {
        this.enqueueAudioChunk(evt.data);
      }
    };
  }

  disconnect() {
    this.stopMic();
    this.flushPlaybackQueue();
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }

  sendUtterance(text, synthesizeAudio = true) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          type: "utterance",
          text,
          synthesize_audio: synthesizeAudio,
        })
      );
    }
  }

  triggerBargeIn() {
    this.flushPlaybackQueue();
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "barge_in" }));
    }
  }

  async startMic() {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      throw new Error("Connect WebSocket session before enabling microphone.");
    }
    this.micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    this.audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    const source = this.audioCtx.createMediaStreamSource(this.micStream);
    // 512 samples @ 16kHz = 32ms frame (~30ms VAD cadence)
    this.processor = this.audioCtx.createScriptProcessor(512, 1, 1);

    this.processor.onaudioprocess = (e) => {
      const float32 = e.inputBuffer.getChannelData(0);
      const pcm16 = new Int16Array(float32.length);
      let sumSq = 0;
      for (let i = 0; i < float32.length; i++) {
        const clamped = Math.max(-1, Math.min(1, float32[i]));
        pcm16[i] = clamped < 0 ? clamped * 32768 : clamped * 32767;
        sumSq += clamped * clamped;
      }
      const rms = Math.sqrt(sumSq / float32.length);
      if (this.onAudioLevel) this.onAudioLevel(rms);

      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(pcm16.buffer);
      }
    };

    source.connect(this.processor);
    this.processor.connect(this.audioCtx.destination);
  }

  stopMic() {
    if (this.processor) {
      this.processor.disconnect();
      this.processor = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }
    if (this.audioCtx) {
      this.audioCtx.close();
      this.audioCtx = null;
    }
  }

  enqueueAudioChunk(arrayBuffer) {
    const blob = new Blob([arrayBuffer], { type: "audio/mpeg" });
    const url = URL.createObjectURL(blob);
    this.audioQueue.push(url);
    if (!this.isPlaying) {
      this._playNext();
    }
  }

  _playNext() {
    if (this.audioQueue.length === 0) {
      this.isPlaying = false;
      this.currentAudio = null;
      return;
    }
    this.isPlaying = true;
    const url = this.audioQueue.shift();
    const audio = new Audio(url);
    this.currentAudio = audio;
    audio.onended = () => {
      URL.revokeObjectURL(url);
      this._playNext();
    };
    audio.onerror = () => {
      URL.revokeObjectURL(url);
      this._playNext();
    };
    audio.play().catch(() => this._playNext());
  }

  flushPlaybackQueue() {
    if (this.currentAudio) {
      this.currentAudio.pause();
      this.currentAudio = null;
    }
    while (this.audioQueue.length > 0) {
      URL.revokeObjectURL(this.audioQueue.shift());
    }
    this.isPlaying = false;
  }
}