"use strict";

(function () {
  const csrfMeta = document.querySelector('meta[name="facelock-csrf"]');
  const CSRF_TOKEN = csrfMeta ? csrfMeta.getAttribute("content") || "" : "";

  const MODE_LABELS = {
    intruder_guard: "Intruder Guard",
    shoulder_surf: "Shoulder-Surf Shield",
    walk_away: "Walk-Away Auto-Lock",
  };

  const ENROLL_POSES = [
    {
      angle: "front",
      stepNum: 1,
      prompt: "Step 1/3: Look straight ahead — capturing automatically…",
      settlePrompt: "Look straight ahead…",
    },
    {
      angle: "left",
      stepNum: 2,
      prompt: "Step 2/3: Turn slightly left (~15°, keep both eyes visible)…",
      settlePrompt: "Great! Now turn slightly left (~15°, keep both eyes visible)…",
    },
    {
      angle: "right",
      stepNum: 3,
      prompt: "Step 3/3: Turn slightly right (~15°, keep both eyes visible)…",
      settlePrompt: "Almost done! Turn slightly right (~15°, keep both eyes visible)…",
    },
  ];
  const SAMPLES_PER_POSE = 2;
  const TOTAL_REQUIRED = ENROLL_POSES.length * SAMPLES_PER_POSE;

  let currentStatus = null;
  let previewVisible = true;
  let previewObjectUrl = null;
  let enrollModalOpen = false;
  let enrollComplete = false;
  let autoCaptureRunning = false;
  let autoCaptureAbort = false;
  let activePose = null;
  let poseCounts = { front: 0, left: 0, right: 0 };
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
  const startAutoCaptureBtn = document.getElementById("start-autocapture-btn");
  const reenrollBtn = document.getElementById("reenroll-btn");
  const doneEnrollBtn = document.getElementById("done-enroll-btn");
  const resetFaceBtn = document.getElementById("reset-face-btn");
  const enrollFaceBanner = document.getElementById("enroll-face-banner");
  const enrollPreviewWrap = document.getElementById("enroll-preview-wrap");
  const enrollPreviewImg = document.getElementById("enroll-preview-img");
  const enrollPreviewPlaceholder = document.getElementById("enroll-preview-placeholder");
  const enrollBody = document.getElementById("enroll-body");
  const enrollDoneBox = document.getElementById("enroll-done-box");
  const enrollDoneSub = document.getElementById("enroll-done-sub");
  const enrollProgressLabel = document.getElementById("enroll-progress-label");
  const enrollProgressTrack = document.getElementById("enroll-progress-track");
  const enrollProgressFill = document.getElementById("enroll-progress-fill");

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

    // Update enrollment face banner while idle (before Start Auto-Capture is running)
    if (enrollModalOpen && !autoCaptureRunning && !enrollComplete && st.enrollment && st.enrollment.active) {
      const count = st.enrollment.live_face_count;
      if (count === 1) {
        enrollFaceBanner.textContent = "1 face detected — click Start Auto-Capture when ready";
        enrollFaceBanner.className = "face-banner banner-ok";
      } else if (count === 0) {
        enrollFaceBanner.textContent = "No face detected — center your face in front of the camera";
        enrollFaceBanner.className = "face-banner banner-warn";
      } else if (typeof count === "number" && count > 1) {
        enrollFaceBanner.textContent = "Multiple faces detected (" + count + ") — ask bystanders to step aside";
        enrollFaceBanner.className = "face-banner banner-err";
      } else {
        enrollFaceBanner.textContent = "Camera ready — position your face in the frame";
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

  function sleepMs(ms) {
    return new Promise(function (resolve) {
      setTimeout(resolve, ms);
    });
  }

  function flashPreviewCapture() {
    enrollPreviewWrap.classList.add("capture-flash");
    setTimeout(function () {
      enrollPreviewWrap.classList.remove("capture-flash");
    }, 240);
  }

  function updateEnrollmentUI() {
    let total = 0;
    ENROLL_POSES.forEach(function (pose) {
      const count = poseCounts[pose.angle] || 0;
      total += count;
      const stepEl = document.querySelector('.enroll-step[data-angle="' + pose.angle + '"]');
      const stateEl = document.getElementById("angle-state-" + pose.angle);
      const done = count >= SAMPLES_PER_POSE;
      const isCurrent = activePose === pose.angle && !done;
      if (stepEl) {
        stepEl.classList.toggle("captured", done);
        stepEl.classList.toggle("active", isCurrent);
      }
      if (stateEl) {
        stateEl.textContent = done
          ? "Captured ✓ (" + count + " / " + SAMPLES_PER_POSE + ")"
          : count + " / " + SAMPLES_PER_POSE + " captured";
      }
    });
    const pct = Math.min(100, Math.round((total / TOTAL_REQUIRED) * 100));
    enrollProgressLabel.textContent = total + " / " + TOTAL_REQUIRED + " samples";
    enrollProgressTrack.setAttribute("aria-valuenow", String(total));
    enrollProgressFill.style.width = pct + "%";
  }

  async function openEnrollmentModal() {
    autoCaptureAbort = false;
    autoCaptureRunning = false;
    enrollComplete = false;
    activePose = null;
    poseCounts = { front: 0, left: 0, right: 0 };
    updateEnrollmentUI();

    enrollDoneBox.classList.add("hidden");
    enrollBody.classList.remove("hidden");
    startAutoCaptureBtn.classList.remove("hidden");
    startAutoCaptureBtn.disabled = false;
    startAutoCaptureBtn.textContent = "Start Auto-Capture";
    cancelEnrollBtn.classList.remove("hidden");
    reenrollBtn.classList.add("hidden");
    doneEnrollBtn.classList.add("hidden");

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
    autoCaptureAbort = true;
    autoCaptureRunning = false;
    activePose = null;
    enrollModalOpen = false;
    enrollModal.classList.add("hidden");
    if (sendCancel && !enrollComplete) {
      try {
        await apiRequest("POST", "/api/enrollment/cancel", {});
      } catch (_err) {
        // Ignore if already closed.
      }
    }
    await pollStatus();
  }

  async function runAutoCapture() {
    if (autoCaptureRunning || enrollComplete) {
      return;
    }
    autoCaptureRunning = true;
    autoCaptureAbort = false;
    startAutoCaptureBtn.disabled = true;
    startAutoCaptureBtn.textContent = "Capturing…";

    try {
      for (let i = 0; i < ENROLL_POSES.length; i += 1) {
        if (autoCaptureAbort || !enrollModalOpen) {
          return;
        }
        const pose = ENROLL_POSES[i];
        activePose = pose.angle;
        updateEnrollmentUI();

        if (i > 0) {
          enrollFaceBanner.textContent = pose.settlePrompt;
          enrollFaceBanner.className = "face-banner banner-neutral";
          await sleepMs(1200);
          if (autoCaptureAbort || !enrollModalOpen) {
            return;
          }
        }

        while ((poseCounts[pose.angle] || 0) < SAMPLES_PER_POSE) {
          if (autoCaptureAbort || !enrollModalOpen) {
            return;
          }
          enrollFaceBanner.textContent = pose.prompt;
          enrollFaceBanner.className = "face-banner banner-ok";

          let res;
          try {
            res = await apiRequest("POST", "/api/enrollment/capture", { angle: pose.angle });
          } catch (err) {
            showToast(err.message, true);
            await sleepMs(900);
            continue;
          }

          if (autoCaptureAbort || !enrollModalOpen) {
            return;
          }

          if (res.accepted) {
            poseCounts[pose.angle] = res.pose_samples || (poseCounts[pose.angle] || 0) + 1;
            flashPreviewCapture();
            updateEnrollmentUI();
            if (poseCounts[pose.angle] < SAMPLES_PER_POSE) {
              await sleepMs(800);
            }
          } else if (res.status === "multiple_faces") {
            enrollFaceBanner.textContent =
              "Multiple faces detected — ask bystanders to step aside";
            enrollFaceBanner.className = "face-banner banner-err";
            await sleepMs(800);
          } else if (res.status === "no_face") {
            enrollFaceBanner.textContent =
              "Face lost — turn back slightly so both eyes are visible";
            enrollFaceBanner.className = "face-banner banner-warn";
            await sleepMs(650);
          } else {
            enrollFaceBanner.textContent = res.message || "Hold still — retrying capture…";
            enrollFaceBanner.className = "face-banner banner-warn";
            await sleepMs(750);
          }
        }
      }

      if (autoCaptureAbort || !enrollModalOpen) {
        return;
      }

      activePose = null;
      updateEnrollmentUI();
      enrollFaceBanner.textContent = "Saving face profile…";
      enrollFaceBanner.className = "face-banner banner-neutral";

      const completed = await apiRequest("POST", "/api/enrollment/complete", {});
      enrollComplete = true;
      enrollFaceBanner.textContent = "Face Profile Enrolled ✓";
      enrollFaceBanner.className = "face-banner banner-ok";
      enrollDoneSub.textContent =
        "Saved " +
        (completed.encodings_count || TOTAL_REQUIRED) +
        " face encodings and hot-reloaded — ready to arm immediately.";
      enrollBody.classList.add("hidden");
      enrollDoneBox.classList.remove("hidden");
      startAutoCaptureBtn.classList.add("hidden");
      cancelEnrollBtn.classList.add("hidden");
      reenrollBtn.classList.remove("hidden");
      doneEnrollBtn.classList.remove("hidden");
      await pollStatus();
      showToast("Face Profile Enrolled ✓ — ready to arm!", false);
    } catch (err) {
      if (!autoCaptureAbort) {
        showToast("Enrollment error: " + err.message, true);
        startAutoCaptureBtn.disabled = false;
        startAutoCaptureBtn.textContent = "Resume Auto-Capture";
      }
    } finally {
      autoCaptureRunning = false;
    }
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
    } finally {
      if (!currentStatus || !currentStatus.enrolling) {
        armToggleBtn.disabled = false;
      }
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
  doneEnrollBtn.addEventListener("click", function () {
    closeEnrollmentModal(false);
  });
  reenrollBtn.addEventListener("click", openEnrollmentModal);
  startAutoCaptureBtn.addEventListener("click", runAutoCapture);

  resetFaceBtn.addEventListener("click", async function () {
    if (!window.confirm("Delete your saved face profile and disarm FaceLock?")) {
      return;
    }
    try {
      await apiRequest("DELETE", "/api/enrollment");
      enrollComplete = true;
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
