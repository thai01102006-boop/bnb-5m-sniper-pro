import { state, $ } from "./state.js";
import { renderForwardSummary } from "./forward_log.js";

// ---------------- API Helpers & WebSocket ----------------
export async function postJson(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: resp.statusText }));
    throw new Error(err.detail || "Yêu cầu thất bại");
  }
  const updated = await resp.json();
  renderPayload(updated);
  return updated;
}

export async function fetchForwardSummary() {
  if (state.fetchingForward) return;
  state.fetchingForward = true;
  try {
    const resp = await fetch("/api/forward/summary?limit=320", { cache: "no-store" });
    if (!resp.ok) return;
    const data = await resp.json();
    renderForwardSummary(data);
  } catch (_err) {
    // Transient fetch failure; next WS tick or retry handles it
  } finally {
    state.fetchingForward = false;
  }
}

export function connectWs() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${window.location.host}/ws/live`;
  const wsPill = $("badge-ws");

  const ws = new WebSocket(wsUrl);
  state.ws = ws;

  ws.onopen = () => {
    state.wsConnected = true;
    if (wsPill) {
      wsPill.className = "pill ok";
      wsPill.innerHTML = '<span class="dot"></span>WS: Live';
    }
  };

  ws.onmessage = (ev) => {
    if (ev.data === "pong") return;
    try {
      const data = JSON.parse(ev.data);
      if (data && data.type === "pong") return;
      renderPayload(data);
    } catch (_err) {
      // Ignore non-JSON frames
    }
  };

  ws.onclose = () => {
    state.wsConnected = false;
    if (wsPill) {
      wsPill.className = "pill err";
      wsPill.innerHTML = '<span class="dot"></span>WS: Đang nối lại';
    }
    setTimeout(connectWs, 1500);
  };

  ws.onerror = () => {
    ws.close();
  };
}

setInterval(() => {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send("ping");
    if (!state.payload?.forward_summary) {
      fetchForwardSummary();
    }
  } else {
    fetch("/api/state")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (d) renderPayload(d); })
      .catch(() => {});
    if (!state.payload?.forward_summary) {
      fetchForwardSummary();
    }
  }
}, 5000);
