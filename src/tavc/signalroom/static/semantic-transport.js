const ACTION_BY_STATE = Object.freeze({
  low_re_engage: "re_engage",
  confused: "clarify",
  engaged: "continue",
  highly_engaged: "deepen",
});

const EVENT_KINDS = ["manifest", "snapshot", "upsert", "clear", "close"];

export class SemanticTransportClient {
  constructor(sessionId, onUpdate = () => {}) {
    this.sessionId = String(sessionId || "");
    this.onUpdate = onUpdate;
    this.source = null;
    this.config = null;
    this.cues = new Map();
    this.expiryTimer = 0;
    this.lastAckAt = 0;
    this.lastStreamId = 0;
    this.closePromise = null;
    this.resolveClose = null;
  }

  start() {
    if (!this.sessionId || typeof window.EventSource !== "function") return false;
    this.stop();
    this.closePromise = new Promise((resolve) => {
      this.resolveClose = resolve;
    });
    this.source = new EventSource(
      `/api/sessions/${encodeURIComponent(this.sessionId)}/semantic/stream`,
    );
    EVENT_KINDS.forEach((kind) => {
      this.source.addEventListener(kind, (event) => this.consume(event));
    });
    this.expiryTimer = window.setInterval(() => this.expireCues(), 250);
    return true;
  }

  stop() {
    this.source?.close();
    this.source = null;
    window.clearInterval(this.expiryTimer);
    this.expiryTimer = 0;
    this.cues.clear();
    this.finishCloseWait(false);
  }

  async waitForClose(timeoutMs = 1200) {
    if (!this.closePromise) return false;
    let timeoutId = 0;
    const timeout = new Promise((resolve) => {
      timeoutId = window.setTimeout(() => resolve(false), Math.max(Number(timeoutMs) || 0, 0));
    });
    const delivered = await Promise.race([this.closePromise, timeout]);
    window.clearTimeout(timeoutId);
    return delivered;
  }

  finishCloseWait(delivered) {
    this.resolveClose?.(Boolean(delivered));
    this.resolveClose = null;
  }

  consume(event) {
    let envelope;
    try {
      envelope = JSON.parse(event.data);
    } catch (_) {
      return;
    }
    const streamId = Number(envelope.stream_id);
    if (!Number.isInteger(streamId) || streamId < 0) return;
    this.lastStreamId = Math.max(this.lastStreamId, streamId);
    const record = envelope.record || {};
    switch (envelope.kind) {
      case "manifest":
        this.config = record;
        break;
      case "snapshot":
        this.consumeSnapshot(record);
        break;
      case "upsert":
        this.consumeUpsert(record);
        break;
      case "clear":
        this.cues.delete(String(record.participant_key || ""));
        this.emitUpdate();
        break;
      case "close":
        this.cues.clear();
        this.emitUpdate();
        this.finishCloseWait(true);
        this.stop();
        break;
      default:
        return;
    }
    this.acknowledge(envelope);
  }

  consumeSnapshot(record) {
    const now = performance.now();
    this.cues.clear();
    (Array.isArray(record.cues) ? record.cues : []).forEach((cue) => {
      const participantKey = String(cue.participant_key || "");
      const leaseRemaining = Math.max(Number(cue.lease_remaining_ms || 0), 0);
      if (!participantKey || leaseRemaining <= 0) return;
      this.cues.set(participantKey, {
        ...cue,
        expiresAt: now + leaseRemaining,
      });
    });
    this.emitUpdate();
  }

  consumeUpsert(record) {
    const participantKey = String(record.participant_key || "");
    const state = String(record.state || "");
    const ttlMs = Math.max(Number(this.config?.cue_ttl_s || 6) * 1000, 1);
    if (!participantKey || !ACTION_BY_STATE[state]) return;
    this.cues.set(participantKey, {
      participant_key: participantKey,
      state,
      action: String(record.action_override || ACTION_BY_STATE[state]),
      policy_status: String(record.policy_override || "show_feedback"),
      page_index: Number(record.page_index || 1),
      position_code: record.position_code ?? null,
      expiresAt: performance.now() + ttlMs,
    });
    this.emitUpdate();
  }

  expireCues() {
    const now = performance.now();
    let changed = false;
    this.cues.forEach((cue, key) => {
      if (Number(cue.expiresAt || 0) > now) return;
      this.cues.delete(key);
      changed = true;
    });
    if (changed) this.emitUpdate();
  }

  emitUpdate() {
    const cues = [...this.cues.values()]
      .map(({ expiresAt, ...cue }) => ({ ...cue }))
      .sort((first, second) => first.participant_key.localeCompare(second.participant_key));
    this.onUpdate({
      stream_id: this.lastStreamId,
      connected: this.source?.readyState === EventSource.OPEN,
      cues,
    });
  }

  acknowledge(envelope) {
    const now = performance.now();
    if (now - this.lastAckAt < 500) return;
    this.lastAckAt = now;
    const publishedAt = Number(envelope.published_at_epoch_ms);
    const latencyMs = Number.isFinite(publishedAt) ? Math.max(Date.now() - publishedAt, 0) : 0;
    fetch(`/api/sessions/${encodeURIComponent(this.sessionId)}/semantic/ack`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stream_id: envelope.stream_id, latency_ms: latencyMs }),
      keepalive: true,
    }).catch(() => {});
  }
}
