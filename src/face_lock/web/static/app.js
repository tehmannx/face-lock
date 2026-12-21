"use strict";

(function () {
  const csrfMeta = document.querySelector('meta[name="facelock-csrf"]');
  const CSRF_TOKEN = csrfMeta ? csrfMeta.getAttribute("content") || "" : "";

  const MODE_LABELS = {
    intruder_guard: "Intruder Guard",
    shoulder_surf: "Shoulder-Surf Shield",
    walk_away: "Walk-Away Auto-Lock",
  };

  let currentStatus = null;
  let previewVisible = true;
  let previewObjectUrl = null;
  let enrollModalOpen = false;
  let capturedAngles = new Set();
  let toastTimer = null;
  let statusInFlight = false;
  let previewInFlight = false;

  // DOM refs
  const statusPill = document.getElementById("status-pill");
  const enrollBadgeBtn = document.getElementById("enroll-badge-btn");
  const enrollBadgeDot = document.getElementById("enroll-badge-dot");
  const enrollBadgeText = document.getElementById("enroll-badge-text");
  const armToggleBtn = document.getElementById("arm-toggle-btn");
  const toastEl = document.getElementById("toast");

  const activeModeSummary = document.getElementById("active-mode-summary");
  const togglePreviewBtn = document.getElementById("toggle-preview-btn");
  const openEnrollBtn = document.getElementById("open-enroll-btn");
  const previewImg = document.getElementById("preview-img");
  const previewPlaceholder = document.getElementById("preview-placeholder");
  const previewPlaceholderText = document.getElementById("preview-placeholder-text");
  const metricCamera = document.getElementById("metric-camera");
  const metricStreak = document.getElementById("metric-streak");
  const metricLastLock = document.getElementById("metric-last-lock");
  const activityList = document.getElementById("activity-list");

  const modeCards = document.querySelectorAll("[data-mode]");
  const walkAwayInput = document.getElementById("walk-away-input");

  const toleranceSlider = document.getElementById("tolerance-slider");
  const toleranceBadge = document.getElementById("tolerance-badge");
  const streakInput = document.getElementById("streak-input");
  const surfStreakInput = document.getElementById("surf-streak-input");
  const graceInput = document.getElementById("grace-input");
  const cooldownInput = document.getElementById("cooldown-input");
  const saveSettingsBtn = document.getElementById("save-settings-btn");

  const tgStatusPill = document.getElementById("tg-status-pill");
  const tgTokenInput = document.getElementById("tg-token-input");
  const tgChatInput = document.getElementById("tg-chat-input");
  const saveTgBtn = document.getElementById("save-tg-btn");
  const clearTgBtn = document.getElementById("clear-tg-btn");
  const testTgBtn = document.getElementById("test-tg-btn");
  const tgTestFeedback = document.getElementById("tg-test-feedback");

  const snapshotsGrid = document.getElementById("snapshots-grid");
  const refreshSnapsBtn = document.getElementById("refresh-snaps-btn");
  const clearSnapsBtn = document.getElementById("clear-snaps-btn");

  const enrollModal = document.getElementById("enroll-modal");
  const closeEnrollBtn = document.getElementById("close-enroll-btn");
  const cancelEnrollBtn = document.getElementById("cancel-enroll-btn");
  const saveEnrollBtn = document.getElementById("save-enroll-btn");
  const resetFaceBtn = document.getElementById("reset-face-btn");
  const enrollFaceBanner = document.getElementById("enroll-face-banner");
  const enrollPreviewImg = document.getElementById("enroll-preview-img");
  const enrollPreviewPlaceholder = document.getElementById("enroll-preview-placeholder");
  const captureAngleBtns = document.querySelectorAll(".capture-angle-btn");

  function showToast(message, isError) {
    toastEl.textContent = message;
    toastEl.className = "toast " + (isError ? "toast-err" : "toast-ok");
    if (toastTimer) {
      clearTimeout(toastTimer);
    }
    toastTimer = setTimeout(function () {
      toastEl.className = "toast hidden";
    }, 4500);
  }

  async function apiRequest(method, url, body) {
    const headers = {};
    if (method !== "GET" && method !== "HEAD") {
      headers["X-FaceLock-Token"] = CSRF_TOKEN;
      if (body !== undefined) {
        headers["Content-Type"] = "application/json";
      }
    }
    const resp = await fetch(url, {
      method: method,
      credentials: "same-origin",
      headers: headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const text = await resp.text();
    let data = {};
    if (text) {
      try {
        data = JSON.parse(text);
      } catch (_err) {
        data = { error: text };
      }
    }
    if (!resp.ok) {
      throw new Error(data.error || "Request failed (" + resp.status + ")");
    }
    return data;
  }

  function formatToleranceLabel(val) {
    const num = Number(val);
    let label = "Balanced";
    if (num <= 0.45) {
      label = "Strict";
    } else if (num >= 0.57) {
      label = "Lenient";
    }
    return num.toFixed(2) + " · " + label;
  }

  function updateToleranceBadge() {
    toleranceBadge.textContent = formatToleranceLabel(toleranceSlider.value);
  }

  function renderStatus(st) {
    currentStatus = st;
    const state = st.state || "disarmed";

    const pillMap = {
      armed: { text: "ARMED", cls: "pill pill-armed" },
      disarmed: { text: "DISARMED", cls: "pill pill-disarmed" },
      locked: { text: "LOCKED", cls: "pill pill-locked" },
      enrolling: { text: "ENROLLING", cls: "pill pill-enrolling" },
      camera_error: { text: "CAMERA ERROR", cls: "pill pill-error" },
    };
    const pillInfo = pillMap[state] || pillMap.disarmed;
    statusPill.textContent = pillInfo.text;
    statusPill.className = pillInfo.cls;

    if (st.enrolled) {
      enrollBadgeDot.className = "dot dot-ok";
      enrollBadgeText.textContent = "Enrolled (" + st.encodings_count + ")";
    } else {
      enrollBadgeDot.className = "dot dot-warn";
      enrollBadgeText.textContent = "Not Enrolled";
    }

    if (st.armed) {
      armToggleBtn.textContent = "Disarm";
      armToggleBtn.className = "btn btn-danger";
      armToggleBtn.disabled = false;
    } else {
      armToggleBtn.textContent = "Arm Guard";
      armToggleBtn.className = "btn btn-primary";
      armToggleBtn.disabled = Boolean(st.enrolling);
    }

    const modeLabel = MODE_LABELS[st.mode] || st.mode;
    activeModeSummary.textContent = "Mode: " + modeLabel + " · Camera " + (st.camera_state || "idle");
    metricCamera.textContent = (st.camera_state || "idle").toUpperCase();
    metricStreak.textContent = String(st.unknown_streak || 0) + " / " + String(st.streak_limit || 2);
    metricLastLock.textContent = st.last_lock_reason ? st.last_lock_reason.replace("_", " ") : "None";

    modeCards.forEach(function (card) {
      const active = card.getAttribute("data-mode") === st.mode;
      card.classList.toggle("active", active);
      card.setAttribute("aria-pressed", active ? "true" : "false");
    });

    if (st.tg_configured) {
      tgStatusPill.textContent = "Configured";
      tgStatusPill.className = "pill pill-armed";
    } else {
      tgStatusPill.textContent = "Off";
      tgStatusPill.className = "pill pill-muted";
    }

    // Update enrollment face banner if enrolling
    if (enrollModalOpen && st.enrollment && st.enrollment.active) {
      const count = st.enrollment.live_face_count;
      if (count === 1) {
        enrollFaceBanner.textContent = "1 face detected — ready to capture";
        enrollFaceBanner.className = "face-banner banner-ok";
      } else if (count === 0) {
        enrollFaceBanner.textContent = "No face detected — center your face in front of the camera";
        enrollFaceBanner.className = "face-banner banner-warn";
      } else if (typeof count === "number" && count > 1) {
        enrollFaceBanner.textContent = "Multiple faces detected (" + count + ") — bystanders blocked";
        enrollFaceBanner.className = "face-banner banner-err";
      } else {
        enrollFaceBanner.textContent = "Camera ready — look straight ahead for Step 1";
        enrollFaceBanner.className = "face-banner banner-neutral";
      }
    }

    renderActivity(st.events || []);
  }

  function renderActivity(events) {
    activityList.textContent = "";
    if (!events.length) {
      const li = document.createElement("li");
      li.className = "activity-empty";
      li.textContent = "No activity recorded yet.";
      activityList.appendChild(li);
      return;
    }
    events.forEach(function (ev) {
      const li = document.createElement("li");
      li.className = "activity-item";

      const msg = document.createElement("span");
      msg.textContent = ev.message || ev.kind || "";

      const ts = document.createElement("span");
      ts.className = "activity-time";
      const iso = ev.time_iso || "";
      ts.textContent = iso.includes("T") ? iso.split("T")[1] : iso;

      li.appendChild(msg);
      li.appendChild(ts);
      activityList.appendChild(li);
    });
  }

  function applyConfigToForm(cfg) {
    toleranceSlider.value = String(cfg.tolerance);
    updateToleranceBadge();
    streakInput.value = String(cfg.streak_limit);
    surfStreakInput.value = String(cfg.shoulder_surf_streak);
    graceInput.value = String(cfg.owner_grace);
    cooldownInput.value = String(cfg.lock_cooldown);
    walkAwayInput.value = String(cfg.walk_away_seconds);

    tgChatInput.value = cfg.tg_chat_id || "";
    tgTokenInput.value = "";
    if (cfg.tg_token_set && cfg.tg_token_masked) {
      tgTokenInput.placeholder = "Saved (" + cfg.tg_token_masked + ")";
      clearTgBtn.classList.remove("hidden");
    } else {
      tgTokenInput.placeholder = "123456789:ABCdef...";
      clearTgBtn.classList.add("hidden");
    }
  }

  function formatSnapshotStamp(filename) {
    const m = /^intruder_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})_(\d{6})\.jpg$/.exec(filename);
    if (!m) {
      return filename;
    }
    return m[1] + "-" + m[2] + "-" + m[3] + " " + m[4] + ":" + m[5] + ":" + m[6];
  }

  async function refreshSnapshots() {
    try {
      const data = await apiRequest("GET", "/api/snapshots");
      const list = data.snapshots || [];
      snapshotsGrid.textContent = "";
      if (!list.length) {
        const p = document.createElement("p");
        p.className = "empty-state";
        p.textContent = "No intruder snapshots captured yet.";
        snapshotsGrid.appendChild(p);
        return;
      }
      list.forEach(function (item) {
        const card = document.createElement("div");
        card.className = "snapshot-card";

        const img = document.createElement("img");
        img.className = "snapshot-thumb";
        img.src = item.url;
        img.alt = "Intruder snapshot " + item.filename;
        img.loading = "lazy";

        const meta = document.createElement("div");
        meta.className = "snapshot-meta";
        meta.textContent = formatSnapshotStamp(item.filename);

        card.appendChild(img);
        card.appendChild(meta);
        snapshotsGrid.appendChild(card);
      });
    } catch (err) {
      showToast("Failed to load snapshots: " + err.message, true);
    }
  }

  async function pollStatus() {
    if (statusInFlight) {
      return;
    }
    statusInFlight = true;
    try {
      const st = await apiRequest("GET", "/api/status");
      renderStatus(st);
    } catch (_err) {
      // Transient poll failure ignored; next tick retries.
    } finally {
      statusInFlight = false;
    }
  }

  async function pollPreview() {
    if (previewInFlight || document.hidden) {
      return;
    }
    const targetImg = enrollModalOpen ? enrollPreviewImg : previewImg;
    const targetPlaceholder = enrollModalOpen ? enrollPreviewPlaceholder : previewPlaceholder;

    if (!enrollModalOpen && !previewVisible) {
      previewImg.classList.add("hidden");
      previewPlaceholder.classList.remove("hidden");
      previewPlaceholderText.textContent = "Preview hidden.";
      return;
    }

    if (!enrollModalOpen && (!currentStatus || currentStatus.camera_state === "idle" || currentStatus.camera_state === "paused")) {
      previewImg.classList.add("hidden");
      previewPlaceholder.classList.remove("hidden");
      previewPlaceholderText.textContent =
        currentStatus && currentStatus.paused_for_lock
          ? "Screen locked — camera paused until unlock."
          : "Camera idle — arm protection or start enrollment to view preview.";
      return;
    }

    previewInFlight = true;
    try {
      const resp = await fetch("/api/preview.jpg?t=" + Date.now(), {
        credentials: "same-origin",
        cache: "no-store",
      });
      if (resp.status === 204 || !resp.ok) {
        targetImg.classList.add("hidden");
        targetPlaceholder.classList.remove("hidden");
        return;
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      targetImg.src = url;
      targetImg.classList.remove("hidden");
      targetPlaceholder.classList.add("hidden");
      if (previewObjectUrl) {
        URL.revokeObjectURL(previewObjectUrl);
      }
      previewObjectUrl = url;
    } catch (_err) {
      // Ignore transient frame poll errors.
    } finally {
      previewInFlight = false;
    }
  }

  function updateEnrollmentUI() {
    ["front", "left", "right"].forEach(function (angle) {
      const stepEl = document.querySelector('.enroll-step[data-angle="' + angle + '"]');
      const stateEl = document.getElementById("angle-state-" + angle);
      const btn = document.querySelector('.capture-angle-btn[data-angle="' + angle + '"]');
      const done = capturedAngles.has(angle);
      if (stepEl) {
        stepEl.classList.toggle("captured", done);
      }
      if (stateEl) {
        stateEl.textContent = done ? "Captured ✓" : "Not captured";
      }
      if (btn) {
        btn.textContent = done ? "Retake" : "Capture";
      }
    });
    saveEnrollBtn.disabled = capturedAngles.size === 0;
  }

  async function openEnrollmentModal() {
    capturedAngles = new Set();
    updateEnrollmentUI();
    enrollFaceBanner.textContent = "Starting camera…";
    enrollFaceBanner.className = "face-banner banner-neutral";
    enrollPreviewImg.classList.add("hidden");
    enrollPreviewPlaceholder.classList.remove("hidden");
    enrollModal.classList.remove("hidden");
    enrollModalOpen = true;

    try {
      await apiRequest("POST", "/api/enrollment/start", {});
      await pollStatus();
    } catch (err) {
      enrollModalOpen = false;
      enrollModal.classList.add("hidden");
      showToast("Could not start enrollment: " + err.message, true);
    }
  }

  async function closeEnrollmentModal(sendCancel) {
    enrollModalOpen = false;
    enrollModal.classList.add("hidden");
    if (sendCancel) {
      try {
        await apiRequest("POST", "/api/enrollment/cancel", {});
      } catch (_err) {
        // Ignore if already closed.
      }
    }
    await pollStatus();
  }

  // Event listeners
  armToggleBtn.addEventListener("click", async function () {
    armToggleBtn.disabled = true;
    try {
      if (currentStatus && currentStatus.armed) {
        const st = await apiRequest("POST", "/api/disarm", {});
        renderStatus(st);
        showToast("Guard disarmed.", false);
      } else {
        const st = await apiRequest("POST", "/api/arm", {});
        renderStatus(st);
        showToast("Guard armed.", false);
      }
    } catch (err) {
      showToast(err.message, true);
      await pollStatus();
    }
  });

  togglePreviewBtn.addEventListener("click", function () {
    previewVisible = !previewVisible;
    togglePreviewBtn.textContent = previewVisible ? "Hide Preview" : "Show Preview";
    pollPreview();
  });

  openEnrollBtn.addEventListener("click", openEnrollmentModal);
  enrollBadgeBtn.addEventListener("click", openEnrollmentModal);

  closeEnrollBtn.addEventListener("click", function () {
    closeEnrollmentModal(true);
  });
  cancelEnrollBtn.addEventListener("click", function () {
    closeEnrollmentModal(true);
  });

  captureAngleBtns.forEach(function (btn) {
    btn.addEventListener("click", async function () {
      const angle = btn.getAttribute("data-angle");
      btn.disabled = true;
      try {
        const res = await apiRequest("POST", "/api/enrollment/capture", { angle: angle });
        if (res.accepted) {
          capturedAngles = new Set(res.captured_angles || []);
          updateEnrollmentUI();
          enrollFaceBanner.textContent = "Captured '" + angle + "' angle (" + capturedAngles.size + "/3).";
          enrollFaceBanner.className = "face-banner banner-ok";
        } else {
          enrollFaceBanner.textContent = res.message || "Capture rejected — retry.";
          enrollFaceBanner.className =
            res.status === "multiple_faces" ? "face-banner banner-err" : "face-banner banner-warn";
        }
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false;
      }
    });
  });

  saveEnrollBtn.addEventListener("click", async function () {
    saveEnrollBtn.disabled = true;
    try {
      const res = await apiRequest("POST", "/api/enrollment/complete", {});
      await closeEnrollmentModal(false);
      showToast("Saved face profile (" + res.encodings_count + " angles). Ready to arm!", false);
    } catch (err) {
      saveEnrollBtn.disabled = false;
      showToast(err.message, true);
    }
  });

  resetFaceBtn.addEventListener("click", async function () {
    if (!window.confirm("Delete your saved face profile and disarm FaceLock?")) {
      return;
    }
    try {
      await apiRequest("DELETE", "/api/enrollment");
      await closeEnrollmentModal(false);
      showToast("Face profile deleted.", false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  modeCards.forEach(function (card) {
    card.addEventListener("click", async function (ev) {
      if (ev.target === walkAwayInput) {
        return;
      }
      const mode = card.getAttribute("data-mode");
      const payload = { mode: mode };
      if (mode === "walk_away") {
        payload.walk_away_seconds = Number(walkAwayInput.value) || 30;
      }
      try {
        const cfg = await apiRequest("POST", "/api/config", payload);
        applyConfigToForm(cfg);
        await pollStatus();
        showToast("Switched mode to " + (MODE_LABELS[mode] || mode) + ".", false);
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  walkAwayInput.addEventListener("change", async function () {
    try {
      const cfg = await apiRequest("POST", "/api/config", {
        walk_away_seconds: Number(walkAwayInput.value),
      });
      applyConfigToForm(cfg);
      showToast("Updated walk-away timeout.", false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  toleranceSlider.addEventListener("input", updateToleranceBadge);

  saveSettingsBtn.addEventListener("click", async function () {
    saveSettingsBtn.disabled = true;
    try {
      const cfg = await apiRequest("POST", "/api/config", {
        tolerance: Number(toleranceSlider.value),
        streak_limit: Number(streakInput.value),
        shoulder_surf_streak: Number(surfStreakInput.value),
        owner_grace: Number(graceInput.value),
        lock_cooldown: Number(cooldownInput.value),
        walk_away_seconds: Number(walkAwayInput.value),
      });
      applyConfigToForm(cfg);
      await pollStatus();
      showToast("Settings saved.", false);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      saveSettingsBtn.disabled = false;
    }
  });

  saveTgBtn.addEventListener("click", async function () {
    saveTgBtn.disabled = true;
    try {
      const payload = { tg_chat_id: tgChatInput.value.trim() };
      const rawToken = tgTokenInput.value.trim();
      if (rawToken) {
        payload.tg_token = rawToken;
      }
      const cfg = await apiRequest("POST", "/api/config", payload);
      applyConfigToForm(cfg);
      await pollStatus();
      showToast("Telegram settings saved.", false);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      saveTgBtn.disabled = false;
    }
  });

  clearTgBtn.addEventListener("click", async function () {
    if (!window.confirm("Remove the saved Telegram bot token?")) {
      return;
    }
    try {
      const cfg = await apiRequest("POST", "/api/config", { clear_tg_token: true });
      applyConfigToForm(cfg);
      await pollStatus();
      showToast("Telegram bot token cleared.", false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  testTgBtn.addEventListener("click", async function () {
    testTgBtn.disabled = true;
    testTgBtn.textContent = "Sending…";
    tgTestFeedback.textContent = "";
    tgTestFeedback.className = "feedback-text";
    try {
      await apiRequest("POST", "/api/telegram/test", {});
      tgTestFeedback.textContent = "Test alert delivered ✓";
      tgTestFeedback.className = "feedback-text feedback-ok";
    } catch (err) {
      tgTestFeedback.textContent = err.message;
      tgTestFeedback.className = "feedback-text feedback-err";
    } finally {
      testTgBtn.disabled = false;
      testTgBtn.textContent = "Send Test Alert";
    }
  });

  refreshSnapsBtn.addEventListener("click", refreshSnapshots);

  clearSnapsBtn.addEventListener("click", async function () {
    if (!window.confirm("Delete all stored intruder snapshots?")) {
      return;
    }
    try {
      const res = await apiRequest("DELETE", "/api/snapshots");
      await refreshSnapshots();
      showToast("Cleared " + (res.deleted || 0) + " snapshot(s).", false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  function scheduleStatusPoll() {
    setTimeout(async function () {
      await pollStatus();
      scheduleStatusPoll();
    }, 1500);
  }

  function schedulePreviewPoll() {
    setTimeout(async function () {
      await pollPreview();
      schedulePreviewPoll();
    }, 350);
  }

  // Initial load & self-scheduling polling loops (prevents overlapping request pileups)
  async function init() {
    try {
      const cfg = await apiRequest("GET", "/api/config");
      applyConfigToForm(cfg);
    } catch (err) {
      showToast("Failed to load config: " + err.message, true);
    }
    await pollStatus();
    await refreshSnapshots();
    await pollPreview();

    scheduleStatusPoll();
    schedulePreviewPoll();
    setInterval(refreshSnapshots, 15000);
  }

  init();
})();
