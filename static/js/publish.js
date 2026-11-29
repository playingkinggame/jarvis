// Publish view: AUTO/MANUAL preview, zip upload and explicit approval.

import { api, busy, el, escapeHtml, listOrEmpty, toast } from "./api.js";

let mode = "auto";
let uploadId = null;
let currentJob = null;
let approving = false;

function manualFields() {
  const topics = el("manual-topics").value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
  return {
    repo_name: el("manual-name").value.trim(),
    description: el("manual-description").value.trim(),
    visibility: el("manual-visibility").value,
    default_branch: el("manual-branch").value.trim() || "main",
    topics,
    license: el("manual-license").value.trim() || null,
    readme: el("manual-readme").value.trim() || null,
  };
}

function source() {
  if (uploadId) return { upload_id: uploadId };
  const folder = el("publish-folder").value.trim();
  if (!folder) throw new Error("Enter a folder path or upload a zip first");
  return { folder_path: folder };
}

function setSourceLabel(text) {
  el("publish-source").textContent = text;
}

async function upload() {
  const input = el("publish-file");
  const file = input.files?.[0];
  if (!file) {
    toast("Choose a .zip file first", "error");
    return;
  }
  const button = el("publish-upload");
  busy(button, true, "Uploading…");
  try {
    const form = new FormData();
    form.append("file", file);
    const data = await api("/api/upload", { method: "POST", form });
    uploadId = data.upload_id;
    setSourceLabel(`Uploaded ${data.filename} · ${data.file_count} files (${data.ignored_count} skipped)`);
    toast("Archive uploaded", "success");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    busy(button, false, "Upload zip");
  }
}

async function preview() {
  const button = el("publish-preview");
  busy(button, true, "Generating…");
  try {
    const src = source();
    const data =
      mode === "auto"
        ? await api("/api/publish/auto", { method: "POST", body: src })
        : await api("/api/publish/manual", { method: "POST", body: { ...src, fields: manualFields() } });
    currentJob = data.job_id;
    renderPreview(data);
    toast("Preview ready — nothing has been pushed", "success");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    busy(button, false, "Build preview");
  }
}

function renderPreview(data) {
  el("preview-panel").classList.remove("is-hidden");
  el("preview-job").textContent = data.mode;
  const sensitive = data.sensitive_files || [];
  const duplicates = data.duplicates || [];
  const commits = data.commit_plan || [];

  el("preview-body").innerHTML = `
    <dl class="kv">
      <dt>repository</dt><dd>${escapeHtml(data.repo_name)}</dd>
      <dt>description</dt><dd>${escapeHtml(data.description || "—")}</dd>
      <dt>visibility</dt><dd>${escapeHtml(data.visibility)}</dd>
      <dt>branch</dt><dd>${escapeHtml(data.default_branch)}</dd>
      <dt>license</dt><dd>${escapeHtml(data.license || "none")}</dd>
      <dt>topics</dt><dd>${escapeHtml((data.topics || []).join(", ") || "—")}</dd>
      <dt>files</dt><dd>${data.file_count ?? 0}</dd>
      <dt>dry run</dt><dd>${data.dry_run ? "yes — nothing will be pushed" : "no"}</dd>
    </dl>
    <div><h3>Commit plan</h3>${listOrEmpty(
      commits,
      (item) => `<div class="card-desc">• ${escapeHtml(item.message)} <span class="muted tiny">(${item.files?.length ?? 0} files)</span></div>`,
      "No commit plan."
    )}</div>
    <div><h3>Sensitive files (never pushed or sent to a model)</h3>${listOrEmpty(
      sensitive,
      (item) => `<div class="card-desc">${escapeHtml(item.path)} — ${escapeHtml(item.reason)}</div>`,
      "None found."
    )}</div>
    <div><h3>Possible duplicates</h3>${listOrEmpty(
      duplicates,
      (item) => `<div class="card-desc">${escapeHtml(item.full_name)} (${Math.round((item.similarity || 0) * 100)}%)</div>`,
      "None found."
    )}</div>
    ${currentJob ? `<p class="muted tiny">Job ${escapeHtml(currentJob)}</p>` : ""}`;
}

async function approve() {
  if (approving) return;
  if (!currentJob) {
    toast("Build a preview first", "error");
    return;
  }
  approving = true;
  const button = el("publish-approve");
  if (button?.disabled) {
    approving = false;
    return;
  }
  busy(button, true, "Publishing…");
  let published = false;
  try {
    const result = await api("/api/publish/approve", {
      method: "POST",
      body: { job_id: currentJob, create_repo: el("publish-create").checked, update_existing: false },
    });
    el("publish-result").textContent = result.dry_run
      ? `DRY_RUN: ${result.commits} commit(s) prepared for ${result.repo_url}; nothing pushed.`
      : `Pushed ${result.commits} commit(s) to ${result.repo_url} (${result.branch}).`;
    published = true;
    toast("Publish step completed", "success");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    approving = false;
    busy(button, false, "Approve & publish");
    if (published) {
      button.disabled = true;
      button.textContent = "Published";
    }
  }
}

export function initPublish() {
  document.querySelectorAll(".seg[data-mode]").forEach((node) => {
    node.addEventListener("click", () => {
      mode = node.dataset.mode;
      document.querySelectorAll(".seg[data-mode]").forEach((other) => {
        other.classList.toggle("is-active", other === node);
      });
      el("manual-fields").classList.toggle("is-hidden", mode !== "manual");
    });
  });

  el("publish-upload")?.addEventListener("click", upload);
  el("publish-preview")?.addEventListener("click", preview);
  el("publish-approve")?.addEventListener("click", approve);
  el("publish-folder")?.addEventListener("input", () => {
    uploadId = null;
    setSourceLabel("");
  });
  setSourceLabel("");
}
