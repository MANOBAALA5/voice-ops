import { CommandCenterRenderer } from "./render.js";
import { VoiceOpsWSClient } from "./ws_client.js";

const renderer = new CommandCenterRenderer({
  onApproveHitl: (disputeId) => client.approveEscalation(disputeId),
});
let micActive = false;

const client = new VoiceOpsWSClient({
  onAudioLevel: (rms) => renderer.drawWaveform(rms),
  onEvent: (msg) => {
    switch (msg.event) {
      case "WS_CONNECTED":
        renderer.setConnectionState("CONNECTED", "live");
        break;
      case "WS_DISCONNECTED":
        renderer.setConnectionState("DISCONNECTED", "default");
        break;
      case "SESSION_READY":
        renderer.appendMessage("system", `Session ${msg.session_id} active for ${msg.customer_id}`);
        loadCustomerProfile(msg.customer_id);
        break;
      case "BARGE_IN_CLEAR":
        renderer.setConnectionState("BARGE-IN INTERRUPT", "interrupted");
        renderer.appendMessage("system", `[VAD BARGE-IN] Audio cleared (${msg.reason})`);
        break;
      case "AGENT_VERDICT":
        renderer.setConnectionState("SPEAKING", "live");
        if (msg.telemetry) renderer.updateTelemetry(msg.telemetry);
        renderer.appendMessage("agent", msg.verdict.spoken_response);
        renderer.renderVerdict(msg);
        loadCustomerProfile(document.getElementById("customer-select").value);
        break;
      case "TELEMETRY":
        renderer.updateTelemetry(msg);
        break;
      case "TURN_COMPLETE":
        renderer.setConnectionState("LISTENING", "live");
        break;
      default:
        break;
    }
  },
});


async function loadCustomerProfile(customerId) {
  const res = await fetch(`/api/customers/${encodeURIComponent(customerId)}`);
  const data = await res.json();
  renderer.renderCustomer(data);
}


function enable3DCardTilt() {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  document.querySelectorAll(".tilt-card").forEach((card) => {
    card.addEventListener("mousemove", (e) => {
      const rect = card.getBoundingClientRect();
      const x = (e.clientX - rect.left) / rect.width - 0.5;
      const y = (e.clientY - rect.top) / rect.height - 0.5;
      card.style.transform = `perspective(1200px) rotateY(${(x * 3.2).toFixed(2)}deg) rotateX(${(-y * 3.2).toFixed(2)}deg)`;
    });
    card.addEventListener("mouseleave", () => {
      card.style.transform = "perspective(1200px) rotateY(0deg) rotateX(0deg)";
    });
  });
}

document.getElementById("customer-select").addEventListener("change", (e) => {
  loadCustomerProfile(e.target.value);
});

document.getElementById("btn-connect").addEventListener("click", () => {
  const customerId = document.getElementById("customer-select").value;
  const sessionId = `call-${Date.now().toString(36)}`;
  client.connect(sessionId, customerId);
});

document.getElementById("btn-mic").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  if (!micActive) {
    try {
      await client.startMic();
      micActive = true;
      btn.textContent = "Stop Mic";
      btn.classList.add("danger");
    } catch (err) {
      renderer.appendMessage("system", `Mic Error: ${err.message}`);
    }
  } else {
    client.stopMic();
    micActive = false;
    btn.textContent = "Enable Mic";
    btn.classList.remove("danger");
  }
});

document.getElementById("btn-barge-in").addEventListener("click", () => {
  client.triggerBargeIn();
});

// Keyboard accessibility: Press Escape anytime to trigger Barge-In Cut
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    client.triggerBargeIn();
  }
});

document.getElementById("utterance-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = document.getElementById("utterance-input");
  const speakToggle = document.getElementById("tts-toggle").checked;
  const text = input.value.trim();
  if (!text) return;
  renderer.appendMessage("user", text);
  client.sendUtterance(text, speakToggle);
  input.value = "";
});


document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const text = chip.dataset.utterance;
    const speakToggle = document.getElementById("tts-toggle").checked;
    renderer.appendMessage("user", text);
    client.sendUtterance(text, speakToggle);
  });
});



enable3DCardTilt();
renderer.drawWaveform(0);
loadCustomerProfile("CUST-101");