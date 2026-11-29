// Theme persistence, sidebar navigation and the header status pill.

import { api, el, escapeHtml, toast } from "./api.js";

const THEME_KEY = "gitpilot.theme";

const VIEWS = {
  chat: ["Chat", "Ask for anything across your GitHub account."],
  repos: ["Repositories", "Browse accounts, branches and pull requests."],
  publish: ["Publish", "Preview a project, then approve the push."],
  profile: ["Profile", "Account intelligence from your GitHub snapshot."],
  memory: ["Memory", "Preferences, recall and generated summaries."],
  activity: ["Activity", "Durable action history and the live event stream."],
  settings: ["Settings", "Runtime switches and provider status."],
};

export function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    /* storage disabled; the in-session theme still applies */
  }
}

export function initTheme() {
  let stored = null;
  try {
    stored = localStorage.getItem(THEME_KEY);
  } catch {
    stored = null;
  }
  const prefersLight = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
  applyTheme(stored || (prefersLight ? "light" : "dark"));
  el("theme-toggle")?.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    applyTheme(current);
  });
}

export function showView(name) {
  const view = VIEWS[name] ? name : "chat";
  document.querySelectorAll(".view").forEach((node) => {
    node.classList.toggle("is-active", node.id === `view-${view}`);
  });
  document.querySelectorAll(".nav-item").forEach((node) => {
    node.classList.toggle("is-active", node.dataset.view === view);
  });
  const [title, subtitle] = VIEWS[view];
  el("view-title").textContent = title;
  el("view-subtitle").textContent = subtitle;
  window.dispatchEvent(new CustomEvent("gitpilot:view", { detail: view }));
  if (location.hash.slice(1) !== view) history.replaceState(null, "", `#${view}`);
}

export function initNavigation() {
  document.querySelectorAll(".nav-item").forEach((node) => {
    node.addEventListener("click", () => showView(node.dataset.view));
  });
  const initial = location.hash.replace("#", "");
  showView(VIEWS[initial] ? initial : "chat");
  window.addEventListener("hashchange", () => {
    const name = location.hash.replace("#", "");
    if (VIEWS[name]) showView(name);
  });
}

export async function refreshStatus() {
  const pill = el("status-pill");
  const providerBadge = el("badge-provider");
  const dryBadge = el("badge-dry-run");
  try {
    const status = await api("/api/status");
    const active = status.providers?.find((item) => item.active) || status.providers?.find((item) => item.configured);
    if (pill) {
      pill.className = `status-pill ${status.db_ok ? "ok" : "err"}`;
      pill.innerHTML = `<span class="pulse"></span> ${escapeHtml(status.app)} ${escapeHtml(status.version)}`;
    }
    if (providerBadge) {
      providerBadge.textContent = active ? `llm: ${active.name}` : "llm: not configured";
      providerBadge.className = `badge ${active ? "ok" : "warn"}`;
    }
    if (dryBadge) {
      dryBadge.textContent = status.dry_run ? "dry run" : "live writes";
      dryBadge.className = `badge ${status.dry_run ? "warn" : "err"}`;
    }
    return status;
  } catch (error) {
    if (pill) {
      pill.className = "status-pill err";
      pill.innerHTML = `<span class="pulse"></span> offline`;
    }
    toast(`Status unavailable: ${error.message}`, "error");
    return null;
  }
}
