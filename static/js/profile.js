// Profile view: cached GitHub intelligence with an explicit refetch.

import { api, busy, el, escapeHtml, fmtDate, listOrEmpty, toast } from "./api.js";

function stat(label, value) {
  return `<div class="stat"><b>${escapeHtml(value ?? "—")}</b><span>${escapeHtml(label)}</span></div>`;
}

function render(profile) {
  const data = profile.data || {};
  const counts = data.counts || {};
  const languages = data.languages || [];
  const warnings = data.warnings || [];
  const pinned = data.pinned || [];
  const stale = data.stale_repos || [];

  el("profile-content").innerHTML = `
    <div class="panel">
      <div class="panel-head">
        <h2>${escapeHtml(data.name || profile.username || "Profile")}</h2>
        <span class="badge">fetched ${escapeHtml(fmtDate(profile.fetched_at))}</span>
      </div>
      <p class="muted">${escapeHtml(data.bio || "No bio set.")}</p>
      <div class="stats">
        ${stat("repositories", counts.repositories)}
        ${stat("private", counts.private_repos)}
        ${stat("stars", counts.stars)}
        ${stat("followers", data.followers)}
        ${stat("following", data.following)}
        ${stat("gists", counts.gists)}
      </div>
    </div>
    <div class="grid two">
      <div class="panel">
        <div class="panel-head"><h2>Languages</h2></div>
        ${listOrEmpty(
          languages.slice(0, 8),
          (item) => `<div class="card-desc">${escapeHtml(item.name || item.language)} — ${escapeHtml(item.percent ?? item.count ?? "")}</div>`,
          "No language data."
        )}
        <div class="panel-head"><h2>Topics</h2></div>
        <div class="card-meta">${(data.topics || [])
          .slice(0, 12)
          .map((topic) => `<span class="pill">${escapeHtml(topic.name || topic)}</span>`)
          .join("") || '<span class="muted small">None</span>'}</div>
      </div>
      <div class="panel">
        <div class="panel-head"><h2>Pinned</h2></div>
        ${listOrEmpty(
          pinned,
          (item) => `<div class="card-desc">${escapeHtml(item.name)} — ${escapeHtml(item.description || "")}</div>`,
          "No pinned repositories."
        )}
        <div class="panel-head"><h2>Needs attention</h2></div>
        ${listOrEmpty(
          warnings,
          (item) => `<div class="card-desc">${escapeHtml(item.message || item)}</div>`,
          "Nothing flagged."
        )}
        <div class="panel-head"><h2>Stale repositories</h2></div>
        ${listOrEmpty(
          stale,
          (item) => `<div class="card-desc">${escapeHtml(item.full_name || item.name)} — ${escapeHtml(fmtDate(item.pushed_at))}</div>`,
          "None."
        )}
      </div>
    </div>
    ${data.security ? `<pre>${escapeHtml(JSON.stringify(data.security, null, 2))}</pre>` : ""}`;
}

async function load(refresh) {
  const button = refresh ? el("profile-refresh") : el("profile-load");
  busy(button, true, refresh ? "Refetching…" : "Loading…");
  try {
    const profile = await api(`/api/profile${refresh ? "?refresh=true" : ""}`);
    render(profile);
  } catch (error) {
    toast(error.message, "error");
  } finally {
    busy(button, false, refresh ? "Refetch from GitHub" : "Load profile");
  }
}

export function initProfile() {
  el("profile-load")?.addEventListener("click", () => load(false));
  el("profile-refresh")?.addEventListener("click", () => load(true));
  window.addEventListener("gitpilot:view", (event) => {
    if (event.detail === "profile" && el("profile-content").querySelector(".panel") === null) {
      load(false);
    }
  });
}
