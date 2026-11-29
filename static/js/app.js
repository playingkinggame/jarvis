// Entry point: boots navigation, status polling and each feature module.

import { initChat } from "./chat.js";
import { initAttach } from "./attach.js";
import { initRepos } from "./repos.js";
import { initPublish } from "./publish.js";
import { initProfile } from "./profile.js";
import { initMemory } from "./memory.js";
import { initActivity } from "./activity.js";
import { initSettings } from "./settings.js";
import { initNavigation, initTheme, refreshStatus } from "./theme.js";

function boot() {
  initTheme();
  initNavigation();

  initChat();
  initAttach();
  initRepos();
  initPublish();
  initProfile();
  initMemory();
  initActivity();
  initSettings();

  refreshStatus();
  setInterval(refreshStatus, 60_000);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}
