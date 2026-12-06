export class VoiceOpsWSClient {
  constructor({ onEvent, onAudioLevel }) {
    this.onEvent = onEvent;
    this.onAudioLevel = onAudioLevel;
    this.ws = null;
    this.audioCtx = null;
    this.micStream = null;
    this.workletNode = null;
    this.sourceNode = null;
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

  approveEscalation(disputeId) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          type: "hitl_approve",
          dispute_id: disputeId,
        })
      );
    }
  }

  async startMic() {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      throw new Error("Connect WebSocket session before enabling microphone.");
    }

    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    await this.audioCtx.audioWorklet.addModule("/static/js/pcm_worklet.js");

    this.sourceNode = this.audioCtx.createMediaStreamSource(this.micStream);
    this.workletNode = new AudioWorkletNode(this.audioCtx, "pcm16-downsample-processor", {
      processorOptions: {
        targetSampleRate: 16000,
        frameSize: 480, // 30ms @ 16kHz = 960 bytes
      },
    });

    this.workletNode.port.onmessage = (event) => {
      const { pcmBuffer, rms } = event.data;
      if (this.onAudioLevel) {
        this.onAudioLevel(rms);
      }
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(pcmBuffer);
      }
    };

    this.sourceNode.connect(this.workletNode);
  }

  stopMic() {
    if (this.workletNode) {
      this.workletNode.port.onmessage = null;
      this.workletNode.disconnect();
      this.workletNode = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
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

