export class CommandCenterRenderer {
  constructor({ onApproveHitl } = {}) {
    this.onApproveHitl = onApproveHitl;
    this.transcriptEl = document.getElementById("transcript-feed");
    this.statusBadge = document.getElementById("conn-status");
    this.ttftEl = document.getElementById("metric-ttft");
    this.ttfaEl = document.getElementById("metric-ttfa");
    this.customerCard = document.getElementById("customer-profile");
    this.verdictCard = document.getElementById("verdict-trace");
    this.hitlContainer = document.getElementById("hitl-queue");
    this.voiceOrb = document.getElementById("voice-orb");
    this.canvas = document.getElementById("waveform");
    this.ctx = this.canvas.getContext("2d");
    this.bars = new Array(52).fill(4);
  }

  setConnectionState(label, variant = "default") {
    this.statusBadge.textContent = label;
    this.statusBadge.className = `badge ${variant}`;

    if (this.voiceOrb) {
      this.voiceOrb.classList.remove("speaking", "interrupted");
      if (label === "SPEAKING") this.voiceOrb.classList.add("speaking");
      if (variant === "interrupted") this.voiceOrb.classList.add("interrupted");
    }
  }

  appendMessage(role, text) {
    const item = document.createElement("div");
    item.className = `msg ${role}`;
    item.textContent = text;
    this.transcriptEl.appendChild(item);
    this.transcriptEl.scrollTop = this.transcriptEl.scrollHeight;
  }

  updateTelemetry({ ttft_ms, ttfa_ms }) {
    if (typeof ttft_ms === "number") {
      this.ttftEl.textContent = `TTFT: ${ttft_ms.toFixed(0)} ms`;
    }
    if (typeof ttfa_ms === "number") {
      this.ttfaEl.textContent = `TTFA: ${ttfa_ms.toFixed(0)} ms`;
    }
  }

  renderCustomer(profile) {
    this.customerCard.replaceChildren();
    if (!profile || profile.error) {
      this.customerCard.textContent = "Customer record unavailable.";
      return;
    }
    const lines = [
      `Account: ${profile.full_name} (${profile.customer_id})`,
      `Loan ID: ${profile.loan_id}  •  EMI: ₹${profile.emi_amount_inr}`,
      `Next Due: ${profile.next_due_date}  •  Reschedules: ${profile.reschedule_count}/2`,
      `Ledger Status: ${profile.status}`,
    ];
    for (const line of lines) {
      const p = document.createElement("div");
      p.textContent = line;
      this.customerCard.appendChild(p);
    }
  }

  renderVerdict(payload) {
    const { verdict, audit_id, tool_output } = payload;
    this.verdictCard.replaceChildren();

    const rows = [
      `Intent: ${verdict.intent}  •  Approved: ${verdict.approved}`,
      `Citation: ${verdict.policy_citation}`,
      `Audit ID: ${audit_id || "N/A (Read-Only Turn)"}`,
    ];
    if (tool_output) {
      rows.push(`DB Mutation: ${JSON.stringify(tool_output)}`);
    }
    for (const text of rows) {
      const div = document.createElement("div");
      div.textContent = text;
      this.verdictCard.appendChild(div);
    }

    if (verdict.requires_hitl) {
      this.addHitlAlert(payload);
    }
  }

  addHitlAlert(payload) {
    const box = document.createElement("div");
    box.className = "card-box hitl-alert rounded-xl border p-3.5 text-sm";

    const title = document.createElement("strong");
    title.textContent = `Supervisor Escalation — ${payload.verdict.intent}`;

    const desc = document.createElement("p");
    desc.textContent = `"${payload.utterance}" (${payload.verdict.policy_citation})`;

    const approveBtn = document.createElement("button");
    approveBtn.className =
      "mt-2 min-h-[38px] rounded-lg bg-amber-400 px-3.5 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-amber-300";
    approveBtn.type = "button";
    approveBtn.textContent = "Approve Escalation";
    approveBtn.addEventListener("click", () => {
      const disputeId = payload.tool_output && payload.tool_output.dispute_id;
      if (disputeId && this.onApproveHitl) {
        this.onApproveHitl(disputeId);
      }
      box.classList.remove("hitl-alert");
      approveBtn.disabled = true;
      approveBtn.textContent = "Approved by Supervisor";
      this.appendMessage("system", `[SUPERVISOR] Approved escalation for ${payload.session_id}`);
    });

    box.append(title, desc, approveBtn);
    this.hitlContainer.prepend(box);
  }

  drawWaveform(rmsLevel = 0) {
    const height = Math.max(4, Math.min(60, Math.round(rmsLevel * 300)));
    this.bars.shift();
    this.bars.push(height);

    if (this.voiceOrb) {
      const scale = 1 + Math.min(0.32, rmsLevel * 1.9);
      this.voiceOrb.style.transform = `scale(${scale.toFixed(3)})`;
    }

    const { width, height: canvasH } = this.canvas;
    this.ctx.clearRect(0, 0, width, canvasH);

    const grad = this.ctx.createLinearGradient(0, 0, width, 0);
    grad.addColorStop(0, "#38bdf8");
    grad.addColorStop(0.5, "#818cf8");
    grad.addColorStop(1, "#10b981");
    this.ctx.fillStyle = grad;

    const barWidth = width / this.bars.length;
    this.bars.forEach((h, i) => {
      const x = i * barWidth + 2;
      const y = (canvasH - h) / 2;
      this.ctx.beginPath();
      this.ctx.roundRect(x, y, Math.max(2.5, barWidth - 4), h, 3);
      this.ctx.fill();
    });
  }
}