// Memory view: stored preferences, cross-source recall and summaries.

import { api, el, escapeHtml, fmtDate, listOrEmpty, toast } from "./api.js";

async function loadMemories() {
  const host = el("memory-list");
  try {
    const items = await api("/api/memory");
    host.innerHTML = listOrEmpty(
      items,
      (item) => `
        <div class="card">
          <div class="card-top">
            <span class="card-title">${escapeHtml(item.key)}</span>
            <button class="ghost tiny" data-delete="${escapeHtml(item.key)}" type="button">Delete</button>
          </div>
          <span class="card-desc">${escapeHtml(item.value)}</span>
          <div class="card-meta"><span>${escapeHtml(fmtDate(item.updated_at))}</span></div>
        </div>`,
      "No memories yet. Ask the assistant to remember a preference."
    );
    host.querySelectorAll("[data-delete]").forEach((button) => {
      button.addEventListener("click", async () => {
        try {
          await api(`/api/memory/${encodeURIComponent(button.dataset.delete)}`, { method: "DELETE" });
          toast("Memory deleted", "success");
          loadMemories();
          loadStats();
        } catch (error) {
          toast(error.message, "error");
        }
      });
    });
  } catch (error) {
    toast(error.message, "error");
  }
}

async function loadStats() {
  try {
    const stats = await api("/api/memory/stats");
    const index = stats.index || {};
    el("memory-stats").innerHTML = `
      <div class="stat"><b>${stats.memories ?? 0}</b><span>memories</span></div>
      <div class="stat"><b>${index.total ?? 0}</b><span>indexed repos</span></div>
      <div class="stat"><b>${stats.actions?.total ?? 0}</b><span>actions / 30d</span></div>
      <div class="stat"><b>${stats.summaries ?? 0}</b><span>summaries</span></div>`;
  } catch (error) {
    el("memory-stats").innerHTML = `<p class="muted small">${escapeHtml(error.message)}</p>`;
  }
}

async function search() {
  const query = el("memory-search").value.trim();
  const host = el("memory-search-results");
  try {
    const result = await api(`/api/memory/search?q=${encodeURIComponent(query)}`);
    host.innerHTML = `
      <p class="muted small">${escapeHtml(result.summary || "")}</p>
      <div><h3>Memories</h3>${listOrEmpty(
        result.memories,
        (item) => `<div class="card-desc">${escapeHtml(item.key)}: ${escapeHtml(item.value)}</div>`,
        "No matching memories."
      )}</div>
      <div><h3>Actions</h3>${listOrEmpty(
        result.actions,
        (item) => `<div class="card-desc">${escapeHtml(item.tool_name)} — ${escapeHtml(item.result_summary)}</div>`,
        "No matching actions."
      )}</div>
      <div><h3>Repositories</h3>${listOrEmpty(
        result.repositories,
        (item) => `<div class="card-desc">${escapeHtml(item.repo_full_name)} — ${escapeHtml(item.description)}</div>`,
        "No matching repositories."
      )}</div>`;
  } catch (error) {
    toast(error.message, "error");
  }
}

async function summary(period) {
  const host = el("summary-out");
  host.innerHTML = `<p class="muted small"><span class="spinner"></span> Generating ${period} summary…</p>`;
  try {
    const result = await api(`/api/memory/summaries?period=${period}`, { method: "POST" });
    host.innerHTML = `<div class="card"><div class="card-top">
        <span class="card-title">${escapeHtml(result.period)} · ${escapeHtml(result.period_key)}</span>
      </div><span class="card-desc">${escapeHtml(result.summary)}</span></div>`;
    loadStats();
  } catch (error) {
    host.innerHTML = `<p class="muted small">${escapeHtml(error.message)}</p>`;
  }
}

export function initMemory() {
  el("memory-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const key = el("memory-key").value.trim();
    const value = el("memory-value").value.trim();
    if (!key || !value) return;
    try {
      await api("/api/memory", { method: "PUT", body: { key, value } });
      el("memory-value").value = "";
      toast("Memory saved", "success");
      loadMemories();
      loadStats();
    } catch (error) {
      toast(error.message, "error");
    }
  });

  el("memory-search-form")?.addEventListener("submit", (event) => {
    event.preventDefault();
    search();
  });
  el("summary-daily")?.addEventListener("click", () => summary("daily"));
  el("summary-weekly")?.addEventListener("click", () => summary("weekly"));
  el("memory-reload")?.addEventListener("click", () => {
    loadMemories();
    loadStats();
  });

  window.addEventListener("gitpilot:view", (event) => {
    if (event.detail === "memory") {
      loadMemories();
      loadStats();
    }
  });
}
