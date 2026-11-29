// Settings view: runtime switches, provider status and the GitHub token check.

import { api, busy, el, escapeHtml, listOrEmpty, toast } from "./api.js";

function renderStatus(settings) {
  el("set-dry-run").checked = Boolean(settings.dry_run);
  el("set-auto-approve").checked = Boolean(settings.auto_approve);
  el("set-owner-name").value = settings.owner_name || "";
  el("set-owner-bio").value = settings.owner_bio || "";
  el("settings-status").innerHTML = `
    <dl class="kv">
      <dt>GitHub user</dt><dd>${escapeHtml(settings.github_username || "not configured")}</dd>
      <dt>tool-call limit</dt><dd>${escapeHtml(settings.max_agent_tool_calls)}</dd>
      <dt>upload limit</dt><dd>${escapeHtml(settings.max_upload_mb)} MB</dd>
      <dt>active provider</dt><dd>${escapeHtml(settings.active_provider || "none yet")}</dd>
    </dl>
    ${listOrEmpty(
      settings.providers,
      (provider) => `<div class="card-desc">${escapeHtml(provider.name)} · ${escapeHtml(provider.model)} · ${
        provider.configured ? '<span class="pill ok">configured</span>' : '<span class="pill fail">missing key</span>'
      }</div>`,
      "No providers reported."
    )}`;
}

async function load() {
  const button = el("settings-reload");
  busy(button, true, "Loading…");
  try {
    renderStatus(await api("/api/settings"));
  } catch (error) {
    toast(error.message, "error");
  } finally {
    busy(button, false, "Reload");
  }
}

async function save() {
  const button = el("settings-save");
  busy(button, true, "Saving…");
  try {
    const updated = await api("/api/settings", {
      method: "PATCH",
      body: {
        dry_run: el("set-dry-run").checked,
        auto_approve: el("set-auto-approve").checked,
        owner_name: el("set-owner-name").value,
        owner_bio: el("set-owner-bio").value,
      },
    });
    renderStatus(updated);
    toast("Settings applied to this process", "success");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    busy(button, false, "Save");
  }
}

async function testGemini() {
  const button = el("gemini-test");
  const host = el("gemini-test-out");
  busy(button, true, "Testing…");
  try {
    const result = await api("/api/settings/providers/gemini/test", { method: "POST" });
    host.innerHTML = `<p class="muted small">${escapeHtml(result.provider)} · ${escapeHtml(result.model)} · ${escapeHtml(
      result.reply || "OK"
    )}</p>`;
    toast("Gemini answered", "success");
  } catch (error) {
    const detail = error.data && error.data.detail;
    const models = detail && typeof detail === "object" ? detail.available_models : null;
    host.innerHTML = `<p class="muted small">${escapeHtml(error.message)}</p>${
      Array.isArray(models) && models.length
        ? `<div class="muted tiny">Models this key can use:</div><pre>${escapeHtml(models.join("\n"))}</pre>`
        : ""
    }`;
    toast(error.message, "error");
  } finally {
    busy(button, false, "Test Gemini");
  }
}

async function checkGithub() {
  const button = el("github-check");
  const host = el("github-check-out");
  busy(button, true, "Checking…");
  try {
    const result = await api("/api/settings/github/check", { method: "POST" });
    const rate = result.rate_limit || {};
    host.innerHTML = `<pre>${escapeHtml(
      JSON.stringify(
        { authenticated: result.authenticated, scopes: result.scopes, rate_limit: rate },
        null,
        2
      )
    )}</pre>`;
    toast("GitHub token is valid", "success");
  } catch (error) {
    host.innerHTML = `<p class="muted small">${escapeHtml(error.message)}</p>`;
    toast(error.message, "error");
  } finally {
    busy(button, false, "Check GitHub token");
  }
}

export function initSettings() {
  el("settings-save")?.addEventListener("click", save);
  el("settings-reload")?.addEventListener("click", load);
  el("gemini-test")?.addEventListener("click", testGemini);
  el("github-check")?.addEventListener("click", checkGithub);
  window.addEventListener("gitpilot:view", (event) => {
    if (event.detail === "settings") load();
  });
}
