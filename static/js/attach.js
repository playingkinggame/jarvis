// "+" attach project: folder browser, project chip, preview card and push.
//
// Browsers cannot reveal a dropped folder's real path, so folder selection goes
// through the server-side browser in /api/fs.  Nothing here ever sends file
// contents anywhere; the backend only returns folder metadata.

import { api, busy, el, escapeHtml, toast } from "./api.js";

const STORAGE_KEY = "gitpilot.project.v1";
const MAX_RENDERED_FILES = 300;

const STATE_LABEL = {
  new: "New project",
  linked_clean: "Up to date",
  linked_dirty: "Changes to push",
  linked_behind: "Behind remote",
  diverged: "Diverged",
  invalid: "Invalid folder",
};

const state = {
  attached: null,
  plan: null,
  planMode: "auto",
  draft: null,
  linkOverride: null,
  repoChoice: "new",
  existingTarget: null,
  approving: false,
  browser: { path: null, parent: null, entries: [], roots: null },
  events: null,
  restoreAttempted: false,
};

export function attachedPath() {
  return state.attached && state.attached.kind === "folder" ? state.attached.path : null;
}

/* -------------------------------------------------------------------------- */
/* Attachment state                                                           */
/* -------------------------------------------------------------------------- */

function persist() {
  try {
    if (!state.attached) {
      localStorage.removeItem(STORAGE_KEY);
      return;
    }
    const { kind, path, uploadId, name } = state.attached;
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ kind, path, uploadId, name }));
  } catch {
    /* storage may be disabled */
  }
}

function clearAttached() {
  state.attached = null;
  state.plan = null;
  state.draft = null;
  state.linkOverride = null;
  state.repoChoice = "new";
  state.existingTarget = null;
  state.approving = false;
  persist();
  renderChip();
  renderSuggestion();
}

async function attachPath(path, { silent = false } = {}) {
  try {
    const data = await api("/api/projects/attach", { method: "POST", body: { path } });
    state.attached = {
      ...data,
      kind: "folder",
      projectId: data.project_id,
      path: data.path,
    };
    state.plan = null;
    state.draft = null;
    state.linkOverride = null;
    state.repoChoice = "new";
    state.existingTarget = null;
    state.planMode = "auto";
    persist();
    renderChip();
    renderSuggestion();
    if (!silent) toast(`Attached ${data.name}`, "success");
    return data;
  } catch (error) {
    if (silent) {
      console.warn("Could not restore the attached project:", error.message);
      clearAttached();
    } else {
      toast(error.message, "error");
    }
    return null;
  }
}

function attachUpload(data) {
  state.attached = {
    kind: "upload",
    uploadId: data.upload_id,
    name: data.filename,
    state: "new",
    path: null,
    projectId: null,
    repo: null,
    changed: [],
    blocked: [],
    warnings: [],
    suggestion: null,
    link_id: null,
  };
  state.plan = null;
  state.repoChoice = "new";
  state.existingTarget = null;
  persist();
  renderChip();
  renderSuggestion();
}

async function restore() {
  if (state.restoreAttempted) return;
  state.restoreAttempted = true;
  let stored = null;
  try {
    stored = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
  } catch {
    stored = null;
  }
  if (!stored) return;
  if (stored.kind === "folder" && stored.path) {
    await attachPath(stored.path, { silent: true });
  } else if (stored.kind === "upload" && stored.uploadId) {
    state.attached = {
      kind: "upload",
      uploadId: stored.uploadId,
      name: stored.name || "uploaded-project",
      state: "new",
      path: null,
      projectId: null,
      repo: null,
      changed: [],
      blocked: [],
      warnings: [],
      suggestion: null,
      link_id: null,
    };
    renderChip();
  }
}

function changedCount(project) {
  return Array.isArray(project.changed) ? project.changed.length : 0;
}

function chipStatus(project) {
  if (project.kind === "upload") return "Uploaded archive · ready to publish";
  const repo = project.repo || {};
  const fullName = repo.owner && repo.name ? `${repo.owner}/${repo.name}` : "";
  if (project.state === "new") {
    const stack = (project.detected_stack || []).slice(0, 3).join(", ");
    return `${project.is_git_repo ? "Git repository" : "Not on GitHub yet"}${stack ? ` · ${stack}` : ""}`;
  }
  if (project.state === "linked_clean") return `${fullName} · up to date`;
  if (project.state === "linked_dirty") return `${fullName} · ${changedCount(project)} changed`;
  if (project.state === "linked_behind") return `${fullName} · behind by ${project.behind}`;
  if (project.state === "diverged") return `${fullName} · diverged (${project.ahead} ahead / ${project.behind} behind)`;
  return STATE_LABEL[project.state] || project.state;
}

function chipAction(project) {
  if (project.kind === "upload") return "Publish";
  if (project.state === "new") return "Publish";
  if (project.state === "linked_dirty") return "Push changes";
  if (project.state === "linked_clean") return "Review";
  return "Review";
}

function renderChip() {
  const chip = el("project-chip");
  if (!chip) return;
  if (!state.attached) {
    chip.classList.add("is-hidden");
    return;
  }
  chip.classList.remove("is-hidden");
  chip.className = `project-chip state-${state.attached.state || "new"}`;
  el("project-chip-name").textContent = state.attached.name || "project";
  el("project-chip-status").textContent = chipStatus(state.attached);
  el("project-chip-action").textContent = chipAction(state.attached);
}

function renderSuggestion() {
  const banner = el("project-suggestion");
  if (!banner) return;
  const project = state.attached;
  if (!project || project.kind !== "folder" || project.state !== "new" || !project.suggestion || state.repoChoice !== "new") {
    banner.classList.add("is-hidden");
    return;
  }
  banner.classList.remove("is-hidden");
  const suggestion = project.suggestion;
  el("project-suggestion-text").textContent =
    `This looks like the existing repository ${suggestion.full_name} ` +
    `(${Math.round((suggestion.similarity || 0) * 100)}% match: ${suggestion.reason}). ` +
    "Link this folder to it instead of creating a duplicate?";
}

/* -------------------------------------------------------------------------- */
/* Menu and folder browser                                                    */
/* -------------------------------------------------------------------------- */

function toggleMenu(force) {
  const menu = el("attach-menu");
  const button = el("attach-button");
  if (!menu || !button) return;
  const open = force ?? menu.classList.contains("is-hidden");
  menu.classList.toggle("is-hidden", !open);
  button.classList.toggle("is-open", open);
  button.setAttribute("aria-expanded", String(open));
  if (open) menu.querySelector("button")?.focus();
}

function closeMenu() {
  toggleMenu(false);
}

function openFolderModal() {
  closeMenu();
  el("folder-modal").classList.remove("is-hidden");
  el("folder-recent-wrap").classList.add("is-hidden");
  el("folder-hint").textContent = "";
  loadRoots().then(() => loadFolder(state.browser.path || null));
  setTimeout(() => el("folder-search")?.focus(), 50);
}

function closeFolderModal() {
  el("folder-modal").classList.add("is-hidden");
}

async function loadRoots() {
  try {
    const roots = await api("/api/fs/roots");
    state.browser.roots = roots;
    const host = el("folder-shortcuts");
    host.innerHTML = (roots.items || [])
      .map(
        (item) =>
          `<button type="button" class="shortcut" data-path="${escapeHtml(item.path)}" title="${escapeHtml(item.path)}">${escapeHtml(item.name)}</button>`
      )
      .join("");
    host.querySelectorAll(".shortcut").forEach((button) => {
      button.addEventListener("click", () => loadFolder(button.dataset.path));
    });
    el("folder-native").classList.toggle("is-hidden", !roots.native_dialog);
  } catch (error) {
    toast(error.message, "error");
  }
}

async function loadFolder(path) {
  const host = el("folder-list");
  if (host) host.innerHTML = `<p class="folder-empty"><span class="spinner"></span> Loading folders…</p>`;
  try {
    const showHidden = el("folder-hidden").checked ? "true" : "false";
    const data = await api(
      `/api/fs/list?path=${encodeURIComponent(path || "")}&show_hidden=${showHidden}&limit=500`
    );
    state.browser.path = data.path;
    state.browser.parent = data.parent;
    state.browser.entries = data.items || [];
    if (el("folder-search").value) el("folder-search").value = "";
    renderCrumbs(data.path);
    renderFolderRows();
    el("folder-hint").textContent = data.truncated
      ? "Showing the first 500 folders here. Use a shortcut, the path bar or the search filter to narrow down."
      : data.empty_message || "";
  } catch (error) {
    if (host) host.innerHTML = `<p class="folder-empty">${escapeHtml(error.message)}</p>`;
    toast(error.message, "error");
  }
}

function renderCrumbs(path) {
  const host = el("folder-crumbs");
  if (!host) return;
  host.innerHTML = "";
  const sep = () => {
    const node = document.createElement("span");
    node.className = "crumb-sep";
    node.textContent = "›";
    return node;
  };
  const crumb = (label, target) => {
    const node = document.createElement("button");
    node.type = "button";
    node.className = "crumb";
    node.textContent = label;
    node.addEventListener("click", () => loadFolder(target));
    return node;
  };
  if (/^[A-Za-z]:[\\/]/.test(path)) {
    const drive = `${path.slice(0, 2)}\\`;
    host.appendChild(crumb(drive, drive));
    let accumulator = drive.slice(0, 2);
    path
      .slice(3)
      .split(/[\\/]+/)
      .filter(Boolean)
      .forEach((part) => {
        accumulator = `${accumulator}\\${part}`;
        host.appendChild(sep());
        host.appendChild(crumb(part, accumulator));
      });
    return;
  }
  host.appendChild(crumb("/", "/"));
  let accumulator = "";
  path
    .split("/")
    .filter(Boolean)
    .forEach((part) => {
      accumulator += `/${part}`;
      host.appendChild(sep());
      host.appendChild(crumb(part, accumulator));
    });
}

function renderFolderRows() {
  const host = el("folder-list");
  if (!host) return;
  const query = el("folder-search").value.trim().toLowerCase();
  const items = (state.browser.entries || []).filter(
    (item) => !query || item.name.toLowerCase().includes(query)
  );
  if (!items.length) {
    host.innerHTML = `<p class="folder-empty">${
      query ? "No folder matches that filter here." : "No sub-folders here. Use “Select this folder” to attach it."
    }</p>`;
    return;
  }
  host.innerHTML = items
    .map(
      (item) => `
      <button type="button" class="folder-row" data-path="${escapeHtml(item.path)}" role="option" title="${escapeHtml(item.path)}">
        <span class="folder-icon" aria-hidden="true">▸</span>
        <span class="folder-name">${escapeHtml(item.name)}</span>
        <span class="folder-badges">
          ${item.is_git_repo ? '<span class="mini-badge git">git</span>' : ""}
          ${item.has_github_origin ? '<span class="mini-badge github">GitHub</span>' : ""}
        </span>
      </button>`
    )
    .join("");
  host.querySelectorAll(".folder-row").forEach((row) => {
    row.addEventListener("click", () => loadFolder(row.dataset.path));
  });
}

async function showRecent() {
  closeMenu();
  el("folder-modal").classList.remove("is-hidden");
  await loadRoots();
  await loadFolder(state.browser.path || null);
  const wrap = el("folder-recent-wrap");
  const host = el("folder-recent");
  try {
    const data = await api("/api/projects/recent?limit=20");
    if (!data.items?.length) {
      wrap.classList.add("is-hidden");
      return;
    }
    wrap.classList.remove("is-hidden");
    host.innerHTML = data.items
      .map(
        (item) => `
        <button type="button" class="folder-row" data-path="${escapeHtml(item.local_path)}" title="${escapeHtml(item.local_path)}">
          <span class="folder-icon" aria-hidden="true">◷</span>
          <span class="folder-name">${escapeHtml(item.name)} <span class="muted tiny">${escapeHtml(item.full_name)}</span></span>
          <span class="folder-badges"><span class="mini-badge github">linked</span></span>
        </button>`
      )
      .join("");
    host.querySelectorAll(".folder-row").forEach((row) => {
      row.addEventListener("click", async () => {
        closeFolderModal();
        await attachPath(row.dataset.path);
      });
    });
  } catch (error) {
    toast(error.message, "error");
  }
}

async function openNativeDialog() {
  const button = el("folder-native");
  busy(button, true, "Opening…");
  try {
    const result = await api("/api/fs/native-dialog", { method: "POST" });
    if (!result.available) {
      toast(result.reason || "The native dialog is unavailable", "error");
      return;
    }
    if (!result.path) {
      toast(result.reason || "No folder was selected", "info");
      return;
    }
    closeFolderModal();
    await attachPath(result.path);
  } catch (error) {
    toast(error.message, "error");
  } finally {
    busy(button, false, "Open native dialog");
  }
}

/* -------------------------------------------------------------------------- */
/* Preview card                                                               */
/* -------------------------------------------------------------------------- */

function openPreview() {
  if (!state.attached) return;
  closeMenu();
  el("project-modal").classList.remove("is-hidden");
  el("project-modal-title").textContent =
    state.attached.kind === "upload" || state.attached.state === "new" ? "Publish project" : "Push changes";
  el("project-modal-subtitle").textContent =
    `${state.attached.name}${state.attached.path ? ` · ${state.attached.path}` : ""}`;
  el("project-progress").textContent = "";
  el("project-progress-wrap").open = false;
  el("project-refresh-plan").classList.toggle("is-hidden", state.attached.kind === "upload");
  el("project-unlink").classList.toggle("is-hidden", !state.attached.link_id);
  if (state.attached.kind === "upload") buildUploadPlan();
  else buildPlan();
}

function captureDraft() {
  const draft = { ...(state.draft || {}) };
  const fields = {
    repo_name: "pc-repo-name",
    description: "pc-description",
    visibility: "pc-visibility",
    license: "pc-license",
    topics: "pc-topics",
    branch: "pc-branch",
    commit_message: "pc-message",
  };
  Object.entries(fields).forEach(([key, id]) => {
    const node = el(id);
    if (node) draft[key] = node.value;
  });
  const pr = el("pc-pr");
  if (pr) draft.create_pr = pr.checked;
  state.draft = draft;
  return draft;
}

function planPayload() {
  const draft = state.draft || {};
  return {
    mode: state.planMode,
    branch: (draft.branch || "").trim() || null,
    commit_message: (draft.commit_message || "").trim() || null,
    repo_name: (draft.repo_name || "").trim() || null,
    description: (draft.description || "").trim() || null,
    visibility: draft.visibility || "private",
    topics: (draft.topics || "")
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean),
    license: (draft.license || "").trim() || null,
    create_pr: Boolean(draft.create_pr),
    link_existing: null,
    push_existing: state.repoChoice === "push" ? state.existingTarget : null,
    link_only: state.repoChoice === "link" ? state.existingTarget : null,
  };
}

async function buildPlan() {
  if (!state.attached || state.attached.kind !== "folder") return;
  if (state.attached.state === "invalid") {
    toast("This folder is no longer valid. Attach it again.", "error");
    return;
  }
  const body = el("project-modal-body");
  body.innerHTML = `<p class="muted small"><span class="spinner"></span> Planning…</p>`;
  const approve = el("project-approve");
  approve.disabled = true;
  try {
    const plan = await api(
      `/api/projects/${encodeURIComponent(state.attached.projectId)}/preview`,
      { method: "POST", body: planPayload() }
    );
    state.plan = plan;
    renderPlan(plan);
  } catch (error) {
    body.innerHTML = `<div class="alert error">${escapeHtml(error.message)}</div>`;
    toast(error.message, "error");
  }
}

async function buildUploadPlan() {
  const body = el("project-modal-body");
  body.innerHTML = `<p class="muted small"><span class="spinner"></span> Building preview…</p>`;
  try {
    const data = await api("/api/publish/auto", {
      method: "POST",
      body: { upload_id: state.attached.uploadId },
    });
    state.plan = {
      kind: "upload",
      job_id: data.job_id,
      state: "new",
      name: data.repo_name,
      repo_name: data.repo_name,
      description: data.description,
      visibility: data.visibility,
      topics: data.topics || [],
      license: data.license,
      commit_plan: data.commit_plan || [],
      changed: [],
      blocked_files: data.sensitive_files || [],
      duplicates: data.duplicates || [],
      messages: [],
      warnings: [`${data.file_count ?? 0} file(s) extracted from the archive.`],
      can_publish: true,
      dry_run: data.dry_run,
      file_count: data.file_count,
      create_pr: false,
    };
    renderPlan(state.plan);
  } catch (error) {
    body.innerHTML = `<div class="alert error">${escapeHtml(error.message)}</div>`;
    toast(error.message, "error");
  }
}

function alertBlock(level, title, lines) {
  const items = (lines || []).filter(Boolean);
  if (!items.length) return "";
  return `<div class="alert ${level}"><strong>${escapeHtml(title)}</strong><ul>${items
    .map((line) => `<li>${escapeHtml(line)}</li>`)
    .join("")}</ul></div>`;
}

function renderPlan(plan) {
  const isNew = plan.kind === "new" || plan.kind === "upload";
  const isUpload = plan.kind === "upload";
  const files = plan.changed || [];
  const blocked = plan.blocked_files || [];
  const skipped = plan.skipped_files || [];
  const commits = plan.commit_plan || [];
  const duplicates = plan.duplicates || [];
  const draft = state.draft || {};
  const repo = plan.repo || {};
  const match = duplicates[0] || null;
  const matchTarget = state.existingTarget || plan.push_existing || plan.link_only || (match && match.full_name) || "";
  const creatingNew = isNew && !isUpload && state.repoChoice === "new";
  const lockFields = isUpload || !creatingNew;
  const fullName = repo.owner && repo.name ? `${repo.owner}/${repo.name}` : matchTarget || null;
  const choiceBlock = match && !isUpload
    ? `<div class="plan-section">
        <h3>Matches an existing repository</h3>
        <p class="muted tiny">Nothing is selected automatically — choose one.</p>
        <label class="check repo-choice">
          <input type="radio" name="pc-repo-choice" data-repo-choice="new" ${state.repoChoice === "new" ? "checked" : ""} />
          <strong>Create new repo</strong> <span class="muted tiny">(${escapeHtml(plan.repo_name || "generated name")})</span>
        </label>
        <label class="check repo-choice">
          <input type="radio" name="pc-repo-choice" data-repo-choice="push" data-target="${escapeHtml(match.full_name)}" ${state.repoChoice === "push" ? "checked" : ""} />
          <strong>Push to ${escapeHtml(match.full_name)}</strong> <span class="muted tiny">${Math.round((match.similarity || 0) * 100)}% similar — commits and pushes to it</span>
        </label>
        <label class="check repo-choice">
          <input type="radio" name="pc-repo-choice" data-repo-choice="link" data-target="${escapeHtml(match.full_name)}" ${state.repoChoice === "link" ? "checked" : ""} />
          <strong>Link to ${escapeHtml(match.full_name)}</strong> <span class="muted tiny">records the link only, nothing is pushed</span>
        </label>
        ${match.html_url ? `<p class="muted tiny"><a href="${escapeHtml(match.html_url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(match.html_url)}</a></p>` : ""}
      </div>`
    : "";

  const selectedCount = files.filter((item) => item.selected && !item.blocked).length;
  const fileRows = files
    .slice(0, MAX_RENDERED_FILES)
    .map(
      (item) => `
      <label class="file-row ${item.blocked ? "is-blocked" : ""}">
        <input type="checkbox" class="file-check" value="${escapeHtml(item.path)}"
          ${item.selected && !item.blocked ? "checked" : ""} ${item.blocked ? "disabled" : ""} />
        <span class="status-badge status-${escapeHtml(item.status)}">${escapeHtml(item.status)}</span>
        <span class="path" title="${escapeHtml(item.path)}">${escapeHtml(item.path)}</span>
      </label>`
    )
    .join("");

  const fields = isNew
    ? `
      ${
        isUpload || !creatingNew
          ? ""
          : `<div class="mode-toggle" role="group" aria-label="Preview mode">
              <button type="button" data-plan-mode="auto" class="${state.planMode === "auto" ? "is-active" : ""}">Auto</button>
              <button type="button" data-plan-mode="manual" class="${state.planMode === "manual" ? "is-active" : ""}">Manual</button>
            </div>`
      }
      <div class="plan-grid">
        <label class="field"><span>Repository name</span>
          <input id="pc-repo-name" maxlength="100" value="${escapeHtml(draft.repo_name ?? plan.repo_name ?? "")}" ${lockFields ? "disabled" : ""} />
        </label>
        <label class="field"><span>Visibility</span>
          <select id="pc-visibility" ${lockFields ? "disabled" : ""}>
            <option value="private" ${(draft.visibility ?? plan.visibility) !== "public" ? "selected" : ""}>Private</option>
            <option value="public" ${(draft.visibility ?? plan.visibility) === "public" ? "selected" : ""}>Public</option>
          </select>
        </label>
        <label class="field"><span>License (SPDX)</span>
          <input id="pc-license" maxlength="40" value="${escapeHtml(draft.license ?? plan.license ?? "")}" ${lockFields ? "disabled" : ""} />
        </label>
        <label class="field"><span>Topics (comma separated)</span>
          <input id="pc-topics" value="${escapeHtml((draft.topics ?? (plan.topics || []).join(", ")))}" ${lockFields ? "disabled" : ""} />
        </label>
      </div>
      <label class="field"><span>Description</span>
        <input id="pc-description" maxlength="350" value="${escapeHtml(draft.description ?? plan.description ?? "")}" ${lockFields ? "disabled" : ""} />
      </label>`
    : `
      <div class="plan-grid">
        <label class="field"><span>Branch</span>
          <input id="pc-branch" maxlength="120" value="${escapeHtml(draft.branch ?? plan.branch ?? "main")}" />
        </label>
        <label class="field"><span>Commit message (Manual)</span>
          <input id="pc-message" maxlength="200" placeholder="Leave empty for the automatic plan"
            value="${escapeHtml(draft.commit_message ?? "")}" />
        </label>
      </div>
      <label class="check"><input type="checkbox" id="pc-pr" ${draft.create_pr ?? plan.create_pr ? "checked" : ""} />
        Create a new branch and open a pull request (does not push the default branch)</label>`;

  el("project-modal-body").innerHTML = `
    ${alertBlock("error", "Push blocked", plan.blocked)}
    ${alertBlock("warning", "Sensitive files — never committed or sent to the model", blocked.map((item) => `${item.path} — ${item.reason}`))}
    ${alertBlock("info", "Notes", plan.messages)}
    ${alertBlock("warning", "Warnings", plan.warnings)}
    ${plan.dry_run ? '<div class="alert warning"><strong>DRY_RUN is on</strong> — approving simulates the commits and push. Nothing is written.</div>' : ""}
    ${choiceBlock}

    <div class="plan-section">
      <h3>${isNew ? (creatingNew ? "New repository" : "Target repository") : "Push target"}</h3>
      ${fullName ? `<p class="small">${escapeHtml(fullName)}${repo.branch ? ` · <span class="muted">${escapeHtml(repo.branch)}</span>` : ""}</p>` : ""}
      ${fields}
    </div>

    ${
      files.length
        ? `<div class="plan-section">
            <h3>Changed files <span class="muted tiny" id="pc-selected-count">${selectedCount} selected</span></h3>
            <div class="select-all">
              <label class="check tiny"><input type="checkbox" id="pc-select-all" ${selectedCount === files.filter((item) => !item.blocked).length ? "checked" : ""} /> Select all</label>
              <span class="muted tiny">${files.length} file(s)${files.length > MAX_RENDERED_FILES ? ` · showing first ${MAX_RENDERED_FILES}` : ""}</span>
            </div>
            <div class="file-table">${fileRows}</div>
          </div>`
        : `<div class="plan-section"><h3>Files</h3><p class="muted small">${plan.file_count ?? 0} file(s) will be published from the archive.</p></div>`
    }

    ${
      skipped.length
        ? `<details class="plan-section"><summary>Skipped (ignored) — ${skipped.length}</summary>
            <p class="muted tiny">These paths are ignored by .gitignore or the GitPilot exclusion list. They are never added to a commit.</p>
            <div class="file-table">${skipped
              .slice(0, MAX_RENDERED_FILES)
              .map(
                (item) => `<div class="file-row is-blocked"><span class="status-badge">SKIP</span><span class="path" title="${escapeHtml(item.path)}">${escapeHtml(item.path)}</span><span class="muted tiny">${escapeHtml(item.reason || "ignored")}</span></div>`
              )
              .join("")}</div></details>`
        : ""
    }

    ${
      commits.length
        ? `<div class="plan-section"><h3>Commit plan</h3><div class="commit-list">${commits
            .map(
              (item) =>
                `<div class="commit-item">• ${escapeHtml(item.message)} <span class="muted tiny">(${item.files?.length ?? 0} files)</span></div>`
            )
            .join("")}</div></div>`
        : ""
    }

    ${
      (plan.diff_preview || []).length
        ? `<details class="plan-section diff-block"><summary>Context sent to the commitment planner (${plan.diff_preview.length} diff(s), secrets skipped)</summary>${(plan.diff_preview || [])
            .map(
              (item) =>
                `<div class="diff-item"><strong>${escapeHtml(item.path)} (${escapeHtml(item.status)})</strong><pre>${escapeHtml(item.diff)}</pre></div>`
            )
            .join("")}</details>`
        : ""
    }

  `;

  document.querySelectorAll("[data-plan-mode]").forEach((button) => {
    button.addEventListener("click", () => {
      captureDraft();
      state.planMode = button.dataset.planMode;
      buildPlan();
    });
  });

  const selectAll = el("pc-select-all");
  if (selectAll) {
    selectAll.addEventListener("change", () => {
      document.querySelectorAll(".file-check:not(:disabled)").forEach((box) => {
        box.checked = selectAll.checked;
      });
      updateSelectedCount();
    });
  }
  document.querySelectorAll(".file-check").forEach((box) => {
    box.addEventListener("change", updateSelectedCount);
  });
  document.querySelectorAll("[data-repo-choice]").forEach((radio) => {
    radio.addEventListener("change", () => {
      captureDraft();
      state.repoChoice = radio.dataset.repoChoice;
      state.existingTarget = radio.dataset.target || null;
      buildPlan();
    });
  });

  const approve = el("project-approve");
  approve.disabled = !plan.can_publish;
  approve.textContent = plan.can_publish
    ? state.repoChoice === "link"
      ? "Approve & link"
      : isNew
        ? "Approve & publish"
        : "Approve & push"
    : "Nothing to approve";
}

function updateSelectedCount() {
  const node = el("pc-selected-count");
  if (!node) return;
  node.textContent = `${document.querySelectorAll(".file-check:checked").length} selected`;
}

async function approveProject() {
  const plan = state.plan;
  const button = el("project-approve");
  if (!plan || !plan.can_publish || button.disabled || state.approving) return;
  state.approving = true;
  captureDraft();

  const linking = Boolean(plan.link_only);
  let files = [];
  if (plan.kind !== "upload" && !linking) {
    files = [...document.querySelectorAll(".file-check:checked")].map((box) => box.value);
    if (!files.length) {
      state.approving = false;
      toast("Select at least one file to commit", "error");
      return;
    }
  }

  beginProgress();
  busy(button, true, linking ? "Linking…" : "Working…");
  let succeeded = false;
  let partialFailure = false;
  try {
    let result;
    if (plan.kind === "upload") {
      result = await api("/api/publish/approve", {
        method: "POST",
        body: { job_id: plan.job_id, create_repo: true, update_existing: false },
      });
    } else {
      result = await api(
        `/api/projects/${encodeURIComponent(state.attached.projectId)}/publish`,
        {
          method: "POST",
          body: {
            job_id: plan.job_id,
            files,
            commit_message: (state.draft?.commit_message || "").trim() || null,
            create_pr: Boolean(state.draft?.create_pr),
          },
        }
      );
    }
    succeeded = true;
    appendProgress(
      result.dry_run
        ? `DRY_RUN complete · ${result.commits} commit(s) planned · nothing pushed`
        : `Pushed ${result.commits} commit(s) to ${result.repo_url || "GitHub"}`
    );
    renderResult(result);
    toast(
      result.dry_run ? "DRY_RUN: nothing was pushed" : "Changes pushed to GitHub",
      result.dry_run ? "info" : "success"
    );
    if (state.attached?.kind === "folder" && state.attached.path) {
      await attachPath(state.attached.path, { silent: true });
    }
  } catch (error) {
    appendProgress(`ERROR ${error.message}`);
    const partial = error?.data?.detail;
    if (partial && typeof partial === "object" && partial.partial) {
      partialFailure = true;
      renderPartial(partial);
    }
    toast(error.message, "error");
  } finally {
    state.approving = false;
    busy(button, false, "Approve");
    button.disabled = succeeded || partialFailure;
    if (partialFailure) button.textContent = "Needs attention";
    if (succeeded) {
      button.textContent = plan.kind === "upload" || plan.kind === "new" ? "Published" : "Pushed";
    }
    setTimeout(closeProgress, 2200);
  }
}

function renderPartial(detail) {
  const body = el("project-modal-body");
  if (!body) return;
  const repoUrl = detail.repo_url || "";
  const link = repoUrl
    ? `<a href="${escapeHtml(repoUrl)}" target="_blank" rel="noopener noreferrer">${escapeHtml(repoUrl)}</a>`
    : "the repository";
  body.insertAdjacentHTML(
    "afterbegin",
    `<div class="alert error">
      <strong>The repository exists, but publishing did not finish.</strong>
      <p>${escapeHtml(detail.message || detail.failed || "The push failed.")}</p>
      <p>Repository: ${link}</p>
      <p class="small"><strong>Succeeded:</strong> ${escapeHtml((detail.succeeded || []).join("; ") || "repository")}</p>
      <p class="small"><strong>Failed:</strong> ${escapeHtml(detail.failed || "push")}</p>
    </div>
    <div class="plan-result">
      <button class="btn" id="project-retry-push" type="button">Retry push</button>
      ${detail.can_delete ? '<button class="btn ghost danger" id="project-delete-repo" type="button">Delete empty repo</button>' : ""}
    </div>`
  );
  el("project-retry-push")?.addEventListener("click", async (event) => {
    const button = event.currentTarget;
    busy(button, true, "Retrying…");
    try {
      await api(
        `/api/projects/${encodeURIComponent(state.attached.projectId)}/retry-push`,
        { method: "POST", body: { job_id: detail.job_id } }
      );
      toast("Retry succeeded", "success");
      await attachPath(state.attached.path, { silent: true });
      closeProjectModal();
    } catch (error) {
      toast(error.message, "error");
      busy(button, false, "Retry push");
    }
  });
  el("project-delete-repo")?.addEventListener("click", async (event) => {
    if (!window.confirm("Delete the empty GitHub repository created by this publish? This cannot be undone.")) {
      return;
    }
    const button = event.currentTarget;
    busy(button, true, "Deleting…");
    try {
      await api(
        `/api/projects/${encodeURIComponent(state.attached.projectId)}/delete-repo`,
        { method: "POST", body: { job_id: detail.job_id, confirm: true } }
      );
      toast("Empty repository deleted", "info");
      await attachPath(state.attached.path, { silent: true });
      closeProjectModal();
    } catch (error) {
      toast(error.message, "error");
      busy(button, false, "Delete empty repo");
    }
  });
}

function renderResult(result) {
  const body = el("project-modal-body");
  if (!body) return;
  const repoUrl = result.repo_url || "";
  const link = repoUrl
    ? `<a href="${escapeHtml(repoUrl)}" target="_blank" rel="noopener noreferrer">${escapeHtml(repoUrl)}</a>`
    : "GitHub";
  const alert = result.duplicate
    ? `<div class="alert warning"><strong>Already running.</strong> Publish job ${escapeHtml(result.job_id)} is handling this project. No second push was started.</div>`
    : result.linked
    ? `<div class="alert success"><strong>Linked.</strong> This folder now points at ${link}; nothing was pushed.</div>`
    : result.dry_run
      ? `<div class="alert warning"><strong>DRY_RUN complete.</strong> ${result.commits ?? 0} commit(s) were planned for ${link}; nothing was committed or pushed.</div>`
      : `<div class="alert success"><strong>Pushed.</strong> ${result.commits ?? 0} commit(s) to ${link}${
          result.branch ? ` on <span class="mono">${escapeHtml(result.branch)}</span>` : ""
        }.</div>`;
  const shas = (result.commit_shas || []).map((sha) => sha.slice(0, 8)).join(", ");
  body.insertAdjacentHTML(
    "afterbegin",
    `${alert}
     ${result.pr_url ? `<div class="alert info"><strong>Pull request:</strong> <a href="${escapeHtml(result.pr_url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(result.pr_url)}</a></div>` : ""}
     ${shas ? `<p class="muted tiny">Commits: ${escapeHtml(shas)}</p>` : ""}
     ${result.warning ? `<div class="alert warning">${escapeHtml(result.warning)}</div>` : ""}
     <div class="plan-result"><button class="btn ghost" id="project-done" type="button">Close</button></div>`
  );
  el("project-done")?.addEventListener("click", closeProjectModal);
  el("project-approve").disabled = true;
}

/* -------------------------------------------------------------------------- */
/* SSE progress                                                               */
/* -------------------------------------------------------------------------- */

function beginProgress() {
  const wrap = el("project-progress-wrap");
  if (wrap) wrap.open = true;
  const log = el("project-progress");
  if (log) log.textContent = "";
  closeProgress();
  try {
    const source = new EventSource((window.__BASE__ || "") + "/api/events");
    state.events = source;
    source.onmessage = (message) => {
      try {
        const event = JSON.parse(message.data);
        const belongs = event.type === "project" || (state.plan && event.job_id === state.plan.job_id);
        if (belongs) appendProgress(`[${event.level || "info"}] ${event.message}`);
      } catch {
        /* ignore malformed frames */
      }
    };
  } catch {
    /* EventSource unavailable: the request still completes */
  }
}

function closeProgress() {
  if (state.events) {
    state.events.close();
    state.events = null;
  }
}

function appendProgress(line) {
  const log = el("project-progress");
  if (!log) return;
  log.textContent += `${new Date().toLocaleTimeString()}  ${line}\n`;
  log.scrollTop = log.scrollHeight;
}

/* -------------------------------------------------------------------------- */
/* Zip upload and drag/drop                                                   */
/* -------------------------------------------------------------------------- */

async function uploadZip(file) {
  if (!file || !/\.zip$/i.test(file.name)) {
    toast("Choose a .zip archive", "error");
    return;
  }
  const toastHost = el("toasts");
  const notice = document.createElement("div");
  notice.className = "toast";
  notice.innerHTML = '<span class="spinner"></span> Uploading archive…';
  toastHost?.appendChild(notice);
  try {
    const form = new FormData();
    form.append("file", file);
    const data = await api("/api/upload", { method: "POST", form });
    attachUpload(data);
    toast(`Uploaded ${data.filename} · ${data.file_count} files`, "success");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    notice.remove();
  }
}

async function handleDrop(event) {
  const transfer = event.dataTransfer;
  if (!transfer) return;
  const item = transfer.items?.[0];
  const entry = item && typeof item.webkitGetAsEntry === "function" ? item.webkitGetAsEntry() : null;
  if (entry?.isDirectory) {
    toast(
      `Browsers cannot reveal the full path of “${entry.name}”. Pick that folder in the browser instead.`,
      "info"
    );
    openFolderModal();
    setTimeout(() => {
      const search = el("folder-search");
      if (search) {
        search.value = entry.name;
        search.dispatchEvent(new Event("input"));
      }
    }, 500);
    return;
  }
  const file = transfer.files?.[0];
  if (file) {
    if (/\.zip$/i.test(file.name)) {
      await uploadZip(file);
      return;
    }
    toast("Drop a .zip archive, or use + → Add project folder.", "error");
    return;
  }
  toast("Use + → Add project folder to attach a local folder.", "info");
}

function initDrop() {
  const shell = document.querySelector(".chat-shell");
  if (!shell) return;
  let depth = 0;
  shell.addEventListener("dragenter", (event) => {
    event.preventDefault();
    depth += 1;
    shell.classList.add("drop-active");
  });
  shell.addEventListener("dragover", (event) => event.preventDefault());
  shell.addEventListener("dragleave", (event) => {
    event.preventDefault();
    depth = Math.max(0, depth - 1);
    if (depth === 0) shell.classList.remove("drop-active");
  });
  shell.addEventListener("drop", (event) => {
    event.preventDefault();
    depth = 0;
    shell.classList.remove("drop-active");
    handleDrop(event);
  });
}

/* -------------------------------------------------------------------------- */
/* Detach / unlink                                                            */
/* -------------------------------------------------------------------------- */

async function detachProject() {
  const project = state.attached;
  if (!project) return;
  const linked = Boolean(project.link_id);
  const message = linked
    ? "Detach this project and forget the GitPilot link? The GitHub repository is not deleted."
    : "Detach this project from the chat?";
  if (!window.confirm(message)) return;
  if (linked && project.projectId) {
    try {
      await api(`/api/projects/${encodeURIComponent(project.projectId)}/link?confirm=true`, {
        method: "DELETE",
      });
    } catch (error) {
      toast(error.message, "error");
      return;
    }
  }
  clearAttached();
  toast("Project detached", "info");
}

async function unlinkFromModal() {
  const project = state.attached;
  if (!project?.link_id) return;
  if (!window.confirm("Unlink this folder? The GitHub repository and its commits are kept.")) return;
  try {
    await api(`/api/projects/${encodeURIComponent(project.projectId)}/link?confirm=true`, {
      method: "DELETE",
    });
    closeProjectModal();
    clearAttached();
    toast("Folder unlinked", "info");
  } catch (error) {
    toast(error.message, "error");
  }
}

/* -------------------------------------------------------------------------- */
/* Wiring                                                                     */
/* -------------------------------------------------------------------------- */

function closeProjectModal() {
  el("project-modal").classList.add("is-hidden");
  closeProgress();
}

function initKeyboard() {
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (!el("project-modal")?.classList.contains("is-hidden")) {
      closeProjectModal();
    } else if (!el("folder-modal")?.classList.contains("is-hidden")) {
      closeFolderModal();
    } else {
      closeMenu();
    }
  });
}

export function initAttach() {
  const button = el("attach-button");
  button?.addEventListener("click", (event) => {
    event.stopPropagation();
    toggleMenu();
  });

  document.querySelectorAll("[data-attach-action]").forEach((item) => {
    item.addEventListener("click", () => {
      const action = item.dataset.attachAction;
      if (action === "folder") openFolderModal();
      else if (action === "zip") {
        closeMenu();
        el("attach-zip-input")?.click();
      } else if (action === "recent") showRecent();
    });
  });

  document.addEventListener("click", (event) => {
    if (!event.target.closest(".attach-wrap")) closeMenu();
  });

  el("attach-zip-input")?.addEventListener("change", async (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) await uploadZip(file);
  });

  el("project-chip-action")?.addEventListener("click", openPreview);
  el("project-chip-detach")?.addEventListener("click", detachProject);
  el("project-modal-close")?.addEventListener("click", closeProjectModal);
  el("project-approve")?.addEventListener("click", approveProject);
  el("project-unlink")?.addEventListener("click", unlinkFromModal);
  el("project-refresh-plan")?.addEventListener("click", () => {
    captureDraft();
    if (state.attached?.kind === "upload") buildUploadPlan();
    else buildPlan();
  });

  el("project-link-existing")?.addEventListener("click", () => {
    const suggestion = state.attached?.suggestion;
    if (!suggestion) return;
    state.repoChoice = "link";
    state.existingTarget = suggestion.full_name;
    renderSuggestion();
    toast(`Will link to ${suggestion.full_name} when you approve`, "info");
    openPreview();
  });
  el("project-create-new")?.addEventListener("click", () => {
    state.repoChoice = "new";
    state.existingTarget = null;
    renderSuggestion();
  });

  el("folder-close")?.addEventListener("click", closeFolderModal);
  el("folder-hidden")?.addEventListener("change", () => loadFolder(state.browser.path));
  el("folder-search")?.addEventListener("input", renderFolderRows);
  el("folder-select")?.addEventListener("click", async () => {
    if (state.browser.path) {
      closeFolderModal();
      await attachPath(state.browser.path);
    }
  });
  el("folder-up")?.addEventListener("click", () => {
    if (state.browser.parent) loadFolder(state.browser.parent);
  });
  el("folder-native")?.addEventListener("click", openNativeDialog);

  [el("folder-modal"), el("project-modal")].forEach((backdrop) => {
    backdrop?.addEventListener("click", (event) => {
      if (event.target !== backdrop) return;
      if (backdrop.id === "folder-modal") closeFolderModal();
      else closeProjectModal();
    });
  });

  initDrop();
  initKeyboard();
  restore();
}
