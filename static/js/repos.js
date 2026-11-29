// Repositories view: list, filter, refresh the local index and inspect a repo.

import { api, busy, el, escapeHtml, fmtDate, listOrEmpty, toast } from "./api.js";

let selected = null;
let timer = null;

function renderList(items, total) {
  const host = el("repos-list");
  if (!host) return;
  el("repos-count").textContent = `${total ?? items.length} total`;
  host.innerHTML = listOrEmpty(
    items,
    (repo) => `
      <div class="card ${selected === repo.full_name ? "is-selected" : ""}" data-repo="${escapeHtml(repo.full_name)}">
        <div class="card-top">
          <span class="card-title">${escapeHtml(repo.full_name)}</span>
          <span class="pill">${repo.private ? "private" : "public"}</span>
        </div>
        <span class="card-desc">${escapeHtml(repo.description || "No description")}</span>
        <div class="card-meta">
          <span>${escapeHtml(repo.language || "—")}</span>
          <span>★ ${repo.stars ?? 0}</span>
          <span>issues ${repo.open_issues ?? 0}</span>
          <span>${escapeHtml(fmtDate(repo.updated_at))}</span>
        </div>
      </div>`,
    "No repositories yet. Set GITHUB_TOKEN, then refresh the index."
  );
  host.querySelectorAll("[data-repo]").forEach((card) => {
    card.addEventListener("click", () => openRepo(card.dataset.repo));
  });
}

async function load() {
  const query = el("repos-search")?.value.trim() || "";
  const button = el("repos-reload");
  busy(button, true, "Loading…");
  try {
    const data = await api(`/api/repos?per_page=50${query ? `&query=${encodeURIComponent(query)}` : ""}`);
    renderList(data.items || [], data.total);
  } catch (error) {
    toast(error.message, "error");
  } finally {
    busy(button, false, "Reload");
  }
}

function section(title, bodyHtml) {
  return `<div><h3>${escapeHtml(title)}</h3>${bodyHtml}</div>`;
}

async function openRepo(fullName) {
  selected = fullName;
  document.querySelectorAll("[data-repo]").forEach((node) => {
    node.classList.toggle("is-selected", node.dataset.repo === fullName);
  });
  const [owner, repo] = fullName.split("/");
  const host = el("repo-detail");
  el("repo-detail-name").textContent = fullName;
  host.innerHTML = `<p class="muted small"><span class="spinner"></span> Loading ${escapeHtml(fullName)}…</p>`;

  const base = `/api/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}`;
  const results = await Promise.allSettled([
    api(base),
    api(`${base}/branches`),
    api(`${base}/pulls?state=open`),
    api(`${base}/issues?state=open`),
    api(`${base}/releases`),
    api(`${base}/security`),
    api(`${base}/webhooks`),
  ]);

  const value = (index) => (results[index].status === "fulfilled" ? results[index].value : null);
  const detail = value(0) || {};
  const branches = value(1)?.items || [];
  const pulls = value(2)?.items || [];
  const issues = value(3)?.items || [];
  const releases = value(4)?.items || [];
  const security = value(5);
  const webhooks = value(6)?.items || [];

  const kv = `
    <dl class="kv">
      <dt>default branch</dt><dd>${escapeHtml(detail.default_branch || "main")}</dd>
      <dt>visibility</dt><dd>${escapeHtml(detail.visibility || (detail.private ? "private" : "public"))}</dd>
      <dt>license</dt><dd>${escapeHtml(detail.license || "none")}</dd>
      <dt>topics</dt><dd>${escapeHtml((detail.topics || []).join(", ") || "—")}</dd>
      <dt>discussions</dt><dd>${detail.has_discussions ? "enabled" : "disabled"}</dd>
      <dt>archived</dt><dd>${detail.archived ? "yes" : "no"}</dd>
    </dl>`;

  const branchHtml = `<div class="card-meta">${branchItems(branches)}</div>`;
  const pullHtml = listOrEmpty(
    pulls,
    (item) =>
      `<div class="card-desc">#${escapeHtml(item.number)} ${escapeHtml(item.title)} <span class="pill">${escapeHtml(item.state)}</span></div>`,
    "No open pull requests."
  );
  const issueHtml = listOrEmpty(
    issues,
    (item) => `<div class="card-desc">#${escapeHtml(item.number)} ${escapeHtml(item.title)}</div>`,
    "No open issues."
  );
  const releaseHtml = listOrEmpty(
    releases,
    (item) => `<div class="card-desc">${escapeHtml(item.tag_name)} ${escapeHtml(item.name || "")}</div>`,
    "No releases."
  );
  const securityHtml = security
    ? `<div class="card-meta">
         <span>${security.available_checks ?? 0} check(s) available</span>
         <span>${security.total_open ?? 0} open alert(s)</span>
       </div>
       <div class="card-desc">${Object.entries(security.checks || {})
         .map(([name, item]) => `${escapeHtml(name)}: ${item.available ? `${item.count} open` : "unavailable"}`)
         .join(" · ")}</div>`
    : `<p class="muted small">Security data unavailable.</p>`;
  const webhookHtml = listOrEmpty(
    webhooks,
    (item) => `<div class="card-desc">${escapeHtml(item.url || "no url")} · ${escapeHtml((item.events || []).join(","))}</div>`,
    "No webhooks."
  );

  host.innerHTML = [
    section("Overview", kv),
    section("Branches", branchHtml),
    section("Open pull requests", pullHtml),
    section("Open issues", issueHtml),
    section("Releases", releaseHtml),
    section("Security", securityHtml),
    section("Webhooks", webhookHtml),
  ].join("");
}

function branchItems(branches) {
  if (!branches.length) return "No branches returned.";
  return branches
    .slice(0, 12)
    .map((item) => `<span>${escapeHtml(item.name)}</span>`)
    .join("");
}

export function initRepos() {
  el("repos-reload")?.addEventListener("click", load);
  el("repos-search")?.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(load, 320);
  });
  el("index-refresh")?.addEventListener("click", async (event) => {
    const button = event.currentTarget;
    busy(button, true, "Indexing…");
    try {
      const result = await api("/api/repos/index/refresh", { method: "POST" });
      toast(`Indexed ${result.refreshed} repositories`, "success");
      await load();
    } catch (error) {
      toast(error.message, "error");
    } finally {
      busy(button, false, "Refresh index");
    }
  });

  window.addEventListener("gitpilot:view", (event) => {
    if (event.detail === "repos") load();
  });
  load();
}
