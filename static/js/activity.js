// Activity view: durable action log plus the live Server-Sent Event feed.

import { api, el, escapeHtml, fmtDate, listOrEmpty, toast } from "./api.js";

let stream = null;
let timer = null;

function renderActions(items, total) {
  el("activity-total").textContent = `${total ?? items.length} recorded`;
  el("activity-list").innerHTML = listOrEmpty(
    items,
    (item) => `
      <div class="card">
        <div class="card-top">
          <span class="card-title">${escapeHtml(item.tool_name)}</span>
          <span class="pill ${escapeHtml(item.risk)}">${escapeHtml(item.risk)}</span>
        </div>
        <span class="card-desc">${escapeHtml(item.result_summary || item.error || "")}</span>
        <div class="card-meta">
          <span>${escapeHtml(fmtDate(item.created_at))}</span>
          ${item.repo ? `<span>${escapeHtml(item.repo)}</span>` : ""}
          <span class="pill ${item.success ? "ok" : "fail"}">${item.success ? "ok" : "failed"}</span>
          ${item.duration_ms != null ? `<span>${item.duration_ms} ms</span>` : ""}
        </div>
      </div>`,
    "No actions recorded yet."
  );
}

async function load() {
  const query = el("activity-search").value.trim();
  const risk = el("activity-risk").value;
  const params = new URLSearchParams({ limit: "60" });
  if (query) params.set("query", query);
  if (risk) params.set("risk", risk);
  try {
    const data = await api(`/api/actions?${params.toString()}`);
    renderActions(data.items || [], data.total);
  } catch (error) {
    toast(error.message, "error");
  }
}

function pushEvent(event) {
  const feed = el("event-feed");
  if (!feed) return;
  const node = document.createElement("div");
  node.className = `event ${event.level || "info"}`;
  node.innerHTML = `<div>${escapeHtml(event.message)}</div>
    <div class="when">${escapeHtml(fmtDate(event.created_at))}${event.repo ? ` · ${escapeHtml(event.repo)}` : ""}</div>`;
  feed.prepend(node);
  while (feed.children.length > 60) feed.lastElementChild?.remove();
}

function connect() {
  if (stream) return;
  const badge = el("events-state");
  stream = new EventSource((window.__BASE__ || "") + "/api/events");
  stream.addEventListener("open", () => {
    if (badge) {
      badge.textContent = "live";
      badge.className = "badge ok";
    }
  });
  stream.onmessage = (message) => {
    try {
      pushEvent(JSON.parse(message.data));
    } catch {
      /* keepalive or malformed frame */
    }
  };
  stream.onerror = () => {
    if (badge) {
      badge.textContent = "reconnecting";
      badge.className = "badge warn";
    }
  };
}

async function loadRecentEvents() {
  try {
    const data = await api("/api/events/recent?limit=40");
    const feed = el("event-feed");
    if (!feed) return;
    feed.innerHTML = "";
    [...(data.items || [])]
      .reverse()
      .forEach((event) => {
        const node = document.createElement("div");
        node.className = `event ${event.level || "info"}`;
        node.innerHTML = `<div>${escapeHtml(event.message)}</div>
          <div class="when">${escapeHtml(fmtDate(event.created_at))}${event.repo ? ` · ${escapeHtml(event.repo)}` : ""}</div>`;
        feed.prepend(node);
      });
  } catch {
    /* history is optional */
  }
}

export function initActivity() {
  el("activity-reload")?.addEventListener("click", load);
  el("activity-search")?.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(load, 320);
  });
  el("activity-risk")?.addEventListener("change", load);

  window.addEventListener("gitpilot:view", (event) => {
    if (event.detail === "activity") {
      load();
      connect();
    }
  });

  load();
  loadRecentEvents();
  connect();
}
