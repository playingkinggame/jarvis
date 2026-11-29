// jsdom check for the hub "+" menu: the menu opens, a folder becomes a chip,
// the chip is sent with the next message, and X removes it.
//
//   npm install --prefix tests/ui
//   node tests/ui/test_hub_attach.mjs

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { JSDOM } from "jsdom";

const here = path.dirname(fileURLToPath(import.meta.url));
const html = await readFile(path.resolve(here, "../../hub/static/index.html"), "utf8");

const PROJECT = "/home/me/Projects/jarvis";
const calls = [];

const reply = (data, status = 200) => ({
  ok: status < 400,
  status,
  json: async () => data,
  text: async () => JSON.stringify(data),
});

function fakeFetch(url, options = {}) {
  const target = String(url);
  calls.push({ url: target, options });
  if (target.startsWith("/api/hub/status")) {
    return Promise.resolve(reply({ dry_run: true, owner: "Owner", providers: [], apps: [] }));
  }
  if (target.startsWith("/api/hub/history")) return Promise.resolve(reply([]));
  if (target.startsWith("/api/hub/chat")) {
    return Promise.resolve(
      reply({ session_id: "s1", mode: "direct", plugin: "github", reply: "Pushed.", steps: [], pending: null, suggestions: [] })
    );
  }
  if (target === "/github/api/fs/roots") {
    return Promise.resolve(
      reply({
        items: [
          { name: "Home", path: "/home/me" },
          { name: "Projects", path: "/home/me/Projects" },
        ],
        native_dialog: true,
      })
    );
  }
  if (target.startsWith("/github/api/fs/list")) {
    const dir = new URLSearchParams(target.split("?")[1] || "").get("path");
    if (dir === "/home/me/Projects") {
      return Promise.resolve(
        reply({ path: dir, parent: "/home/me", items: [{ name: "jarvis", path: PROJECT, is_git_repo: true, has_github_origin: true }] })
      );
    }
    if (dir === PROJECT) {
      return Promise.resolve(reply({ path: dir, parent: "/home/me/Projects", items: [] }));
    }
    return Promise.resolve(
      reply({
        path: "/home/me",
        parent: "/",
        items: [{ name: "Projects", path: "/home/me/Projects", is_git_repo: false, has_github_origin: false }],
      })
    );
  }
  if (target.startsWith("/github/api/projects/recent")) return Promise.resolve(reply({ items: [] }));
  if (target === "/github/api/projects/attach") {
    const body = JSON.parse(options.body);
    assert.equal(body.path, PROJECT);
    return Promise.resolve(
      reply({
        path: PROJECT,
        name: "jarvis",
        state: "linked_dirty",
        is_git_repo: true,
        detected_stack: ["python"],
        changed: [
          { path: "hub/app.py", status: "M" },
          { path: "README.md", status: "M" },
        ],
        repo: { owner: "me", name: "jarvis" },
        project_id: "p_abc",
      })
    );
  }
  return Promise.resolve(reply({ detail: "not found" }, 404));
}

const dom = new JSDOM(html, {
  url: "http://127.0.0.1:8000/",
  runScripts: "dangerously",
  pretendToBeVisual: true,
  beforeParse(window) {
    window.fetch = fakeFetch;
    window.alert = (message) => {
      throw new Error(`unexpected alert: ${message}`);
    };
  },
});

const { document, localStorage, Event, MouseEvent } = dom.window;
const $ = (selector) => document.querySelector(selector);
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
const click = (node) => node.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));

async function waitFor(label, check) {
  for (let i = 0; i < 100; i += 1) {
    if (check()) return;
    await tick();
  }
  throw new Error(`timed out waiting for ${label}`);
}

try {
  await waitFor("the empty state", () => document.querySelector(".empty"));

  // 1. "+" opens the menu
  click($("#att"));
  assert.equal($("#attach-menu").hidden, false, "the + menu should open");
  assert.equal($("#att").getAttribute("aria-expanded"), "true");

  // 2. "Attach project folder" opens the browser with shortcuts and folders
  click($('[data-act="folder"]'));
  assert.equal($("#fmodal").hidden, false, "the folder modal should open");
  await waitFor("shortcuts", () => document.querySelectorAll("#fshort .shortcut").length === 2);
  await waitFor("the home folder list", () => document.querySelector("#flist .frow"));

  [...document.querySelectorAll("#fshort .shortcut")].find((b) => b.textContent === "Projects").click();
  await waitFor("the Projects listing", () =>
    [...document.querySelectorAll("#flist .frow")].some((b) => b.textContent.includes("jarvis"))
  );
  [...document.querySelectorAll("#flist .frow")].find((b) => b.textContent.includes("jarvis")).click();
  await waitFor("the jarvis folder listing", () => $("#flist").textContent.includes("No sub-folders"));
  assert.equal($("#fselect").disabled, false);

  // 3. selecting the folder attaches it and shows the chip
  click($("#fselect"));
  await waitFor("the project chip", () => $("#projchip").hidden === false);
  assert.equal($("#pname").textContent, "jarvis");
  assert.equal($("#pstat").textContent, "me/jarvis · 2 changed");
  assert.equal(JSON.parse(localStorage.getItem("jarvis.project.v1")).path, PROJECT);

  // 4. suggestion chips appear while a project is attached
  assert.equal($("#psugg").hidden, false);
  assert.deepEqual(
    [...$("#psugg").querySelectorAll(".try")].map((b) => b.textContent),
    ["Push my changes", "Publish this folder as a new repo"]
  );

  // 5. the next message carries project_path
  $("#in").value = "push my changes";
  $("#f").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
  await waitFor("the chat request", () => calls.some((c) => c.url.startsWith("/api/hub/chat")));
  assert.equal(JSON.parse(calls.find((c) => c.url.startsWith("/api/hub/chat")).options.body).project_path, PROJECT);
  await waitFor("the reply to render", () => $("#feed").textContent.includes("Pushed."));
  await waitFor("the turn to finish", () => $("#go").disabled === false);
  await tick();
  await tick();

  // 6. X detaches
  click($("#pdetach"));
  assert.equal($("#projchip").hidden, true);
  assert.equal($("#psugg").hidden, true);
  assert.equal(localStorage.getItem("jarvis.project.v1"), null);

  console.log("hub attach UI: OK");
  dom.window.close();
} catch (error) {
  console.error(error);
  dom.window.close();
  process.exitCode = 1;
}
