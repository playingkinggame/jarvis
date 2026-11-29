// Chat view: streaming-free assistant turns with destructive-action approval.

import { api, busy, el, escapeHtml, toast } from "./api.js";
import { attachedPath } from "./attach.js";

const HISTORY_KEY = "gitpilot.messages";
const SESSION_KEY = "gitpilot.session";
const DRAFT_KEY = "gitpilot.draft";

let messages = [];
let sessionId = null;
let pending = null;

function loadState() {
  try {
    messages = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    sessionId = localStorage.getItem(SESSION_KEY) || null;
  } catch {
    messages = [];
    sessionId = null;
  }
  if (!Array.isArray(messages)) messages = [];
}

function saveState() {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(messages.slice(-20)));
    if (sessionId) localStorage.setItem(SESSION_KEY, sessionId);
  } catch {
    /* storage may be disabled */
  }
}

function log() {
  return el("chat-log");
}

function resetLog() {
  const host = log();
  if (host) host.innerHTML = "";
}

function safeLink(url) {
  const raw = url.replaceAll("&amp;", "&");
  return /^(https?:\/\/|\/|#)/i.test(raw) ? url : null;
}

function renderMarkdown(content) {
  let html = escapeHtml(String(content ?? ""));
  const codeBlocks = [];
  const inlineCode = [];

  html = html.replace(/```(?:[A-Za-z0-9_-]+)?\n?([\s\S]*?)```/g, (_match, code) => {
    const token = `\u0000block${codeBlocks.length}\u0000`;
    codeBlocks.push(`<pre><code>${code.replace(/\n$/, "")}</code></pre>`);
    return token;
  });
  html = html.replace(/`([^`\n]+)`/g, (_match, code) => {
    const token = `\u0000inline${inlineCode.length}\u0000`;
    inlineCode.push(`<code>${code}</code>`);
    return token;
  });

  html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (match, label, url) => {
    const href = safeLink(url);
    if (!href) return match;
    return `<a href="${href}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  const lines = html.split(/\n/);
  const output = [];
  let list = null;
  for (const line of lines) {
    const unordered = line.match(/^\s*[-*]\s+(.*)$/);
    const ordered = line.match(/^\s*\d+\.\s+(.*)$/);
    if (unordered || ordered) {
      const kind = unordered ? "ul" : "ol";
      if (list !== kind) {
        if (list) output.push(`</${list}>`);
        output.push(`<${kind}>`);
        list = kind;
      }
      output.push(`<li>${(unordered || ordered)[1]}</li>`);
      continue;
    }
    if (list) {
      output.push(`</${list}>`);
      list = null;
    }
    output.push(line ? `<div>${line}</div>` : "<br>");
  }
  if (list) output.push(`</${list}>`);
  html = output.join("");
  html = html.replace(/\u0000inline(\d+)\u0000/g, (_match, index) => inlineCode[Number(index)]);
  html = html.replace(/\u0000block(\d+)\u0000/g, (_match, index) => codeBlocks[Number(index)]);
  return html;
}

function appendMessage(role, content, meta) {
  const host = log();
  if (!host) return;
  const node = document.createElement("div");
  node.className = `msg ${role}`;
  const initials = role === "user" ? "you" : "AI";
  node.innerHTML = `
    <span class="avatar">${initials}</span>
    <div>
      <div class="bubble">${renderMarkdown(content)}</div>
      ${meta ? `<div class="msg-meta">${escapeHtml(meta)}</div>` : ""}
    </div>`;
  host.appendChild(node);
  host.scrollTop = host.scrollHeight;
}

function appendToolTrace(toolCalls) {
  if (!Array.isArray(toolCalls) || !toolCalls.length) return;
  const host = log();
  const last = host?.lastElementChild;
  if (!last) return;
  const wrap = document.createElement("div");
  wrap.className = "tool-trace";
  wrap.innerHTML = toolCalls
    .map(
      (call) =>
        `<div class="tool-line"><span class="ok">›</span> ${escapeHtml(call.name)} ${escapeHtml(
          JSON.stringify(call.arguments || {})
        ).slice(0, 160)}</div>`
    )
    .join("");
  last.querySelector("div")?.appendChild(wrap);
}

function renderPending() {
  const card = el("pending-card");
  if (!card) return;
  if (!pending) {
    card.classList.add("is-hidden");
    return;
  }
  card.classList.remove("is-hidden");
  el("pending-summary").textContent = pending.summary || pending.tool_name;
  const repoField = el("pending-repo-field");
  if (repoField) {
    const needsName = pending.tool_name === "delete_repo";
    repoField.classList.toggle("is-hidden", !needsName);
    if (needsName) el("pending-repo-name")?.focus();
  }
}

function renderHistory() {
  resetLog();
  if (!messages.length) {
    const host = log();
    if (host) {
      host.innerHTML = `
        <div class="empty-state">
          <span class="brand-mark large"></span>
          <h2>What should we ship?</h2>
          <p class="muted">Try “list my repos”, “open an issue for the README typo”, or “publish this folder”.</p>
          <div class="chips">
            <button class="chip" data-prompt="List my 10 most recently updated repositories." type="button">List my repos</button>
            <button class="chip" data-prompt="Show open pull requests for my repositories." type="button">Open PRs</button>
            <button class="chip" data-prompt="Push my changes to the attached project." type="button">Push my changes</button>
            <button class="chip" data-prompt="Refresh the local repository index and summarize it." type="button">Refresh index</button>
          </div>
        </div>`;
      bindChips();
    }
    return;
  }
  messages.forEach((message) => appendMessage(message.role, message.content));
}

function bindChips() {
  document.querySelectorAll("#chat-log .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const input = el("chat-input");
      input.value = chip.dataset.prompt || chip.textContent;
      input.focus();
    });
  });
}

function saveDraft(text) {
  try {
    if (text) localStorage.setItem(DRAFT_KEY, text);
    else localStorage.removeItem(DRAFT_KEY);
  } catch {
    /* storage may be disabled */
  }
}

async function send(text) {
  const button = el("chat-send");
  const value = text.trim();
  if (!value) return;
  messages.push({ role: "user", content: value });
  if (messages.length === 1) resetLog();
  appendMessage("user", value);
  saveState();
  saveDraft("");

  busy(button, true, "Thinking…");
  try {
    const response = await api("/api/chat", {
      method: "POST",
      body: { messages, session_id: sessionId, project_path: attachedPath() },
    });
    sessionId = response.session_id;
    messages.push({ role: "assistant", content: response.reply || "Done." });
    appendMessage(
      "assistant",
      response.reply || "Done.",
      [response.provider, response.model].filter(Boolean).join(" · ")
    );
    appendToolTrace(response.tool_calls);
    pending = response.pending_confirmation || null;
    renderPending();
    el("chat-meta").textContent = `${messages.length} message(s) · session ${sessionId.slice(0, 8)}`;
    saveState();
  } catch (error) {
    // The turn never reached the assistant: remove the optimistic bubble so a
    // resend adds it exactly once, and keep the text in the composer/draft.
    messages.pop();
    saveState();
    renderHistory();
    saveDraft(value);
    const input = el("chat-input");
    if (input) {
      input.value = value;
      input.focus();
    }
    toast(`${error.message} Your message is still in the box.`, "error");
  } finally {
    busy(button, false, "Send");
  }
}

async function decide(approve) {
  if (!pending || !sessionId) return;
  const current = pending;
  const id = current.id;
  const repoName = el("pending-repo-name")?.value.trim() || "";
  if (approve && current.tool_name === "delete_repo" && !repoName) {
    toast("Type the repository name before approving deletion.", "error");
    el("pending-repo-name")?.focus();
    return;
  }
  try {
    const response = await api(
      `/api/chat/confirmations/${encodeURIComponent(id)}?session_id=${encodeURIComponent(sessionId)}`,
      { method: "POST", body: { approve, repo_name: repoName || null } }
    );
    messages.push({ role: "assistant", content: response.reply || "Done." });
    appendMessage("assistant", response.reply || "Done.");
    appendToolTrace(response.tool_calls);
    pending = response.pending_confirmation || null;
    renderPending();
    saveState();
  } catch (error) {
    pending = current;
    renderPending();
    toast(error.message, "error");
  }
}

export function initChat() {
  loadState();
  renderHistory();

  el("chat-form")?.addEventListener("submit", (event) => {
    event.preventDefault();
    const input = el("chat-input");
    const value = input.value;
    input.value = "";
    send(value);
  });

  el("chat-input")?.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      el("chat-form").requestSubmit();
    }
  });

  el("pending-approve")?.addEventListener("click", () => decide(true));
  el("pending-reject")?.addEventListener("click", () => decide(false));

  el("chat-clear")?.addEventListener("click", async () => {
    const previous = sessionId;
    messages = [];
    sessionId = null;
    pending = null;
    renderPending();
    saveState();
    renderHistory();
    el("chat-meta").textContent = "";
    if (previous) {
      try {
        await api(`/api/memory/chat/${encodeURIComponent(previous)}?confirm=true`, { method: "DELETE" });
      } catch {
        /* history may already be gone */
      }
    }
  });

  const input = el("chat-input");
  if (input) {
    try {
      input.value = localStorage.getItem(DRAFT_KEY) || "";
    } catch {
      /* storage may be disabled */
    }
  }

  if (sessionId) {
    el("chat-meta").textContent = `${messages.length} message(s) · session ${sessionId.slice(0, 8)}`;
  }
}
