// Shared HTTP client and tiny DOM helpers. No framework, no build step.

export async function api(path, { method = "GET", body, form } = {}) {
  const options = { method, headers: {} };
  if (form) {
    options.body = form;
  } else if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }

  const response = await fetch((window.__BASE__ || "") + path, options);
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }

  if (!response.ok) {
    let message = response.statusText || `HTTP ${response.status}`;
    if (data && typeof data === "object" && data.detail) {
      message =
        typeof data.detail === "string"
          ? data.detail
          : data.detail.message || JSON.stringify(data.detail);
    } else if (typeof data === "string" && data) {
      message = data.slice(0, 400);
    }
    const error = new Error(message);
    error.status = response.status;
    error.data = data;
    throw error;
  }
  return data;
}

export const el = (id) => document.getElementById(id);

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function fmtDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function toast(message, level = "info") {
  const host = el("toasts");
  if (!host) return;
  const node = document.createElement("div");
  node.className = `toast ${level}`;
  node.textContent = String(message ?? "");
  host.appendChild(node);
  setTimeout(() => node.remove(), 5200);
}

export function busy(button, isBusy, label) {
  if (!button) return;
  if (isBusy) {
    button.dataset.label = button.textContent;
    button.disabled = true;
    button.innerHTML = `<span class="spinner"></span> ${escapeHtml(label || "Working…")}`;
  } else {
    button.disabled = false;
    button.textContent = button.dataset.label || label || "Done";
  }
}

export function empty(target, message) {
  if (target) target.innerHTML = `<p class="muted small">${escapeHtml(message)}</p>`;
}

export function listOrEmpty(items, renderItem, message) {
  if (!items || !items.length) return `<p class="muted small">${escapeHtml(message)}</p>`;
  return items.map(renderItem).join("");
}
