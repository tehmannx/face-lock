"use strict";

(function () {
  const csrfMeta = document.querySelector('meta[name="facelock-csrf"]');
  const CSRF_TOKEN = csrfMeta ? csrfMeta.getAttribute("content") || "" : "";

  const MODE_LABELS = {
    intruder_guard: "Intruder Guard",
    shoulder_surf: "Shoulder-Surf Shield",
    walk_away: "Walk-Away Auto-Lock",
  };

  // 3-Pose landmark-guided enrollment: Center (2x) -> Slight Left (2x) -> Slight Right (2x) = 6
  const SCAN_TOTAL = 6;
  const SCAN_POLL_MS = 350;
  const YAW_GAUGE_MAX = 0.25;
  const TG_DETECT_POLL_MS = 2500;
  const TG_DETECT_TIMEOUT_MS = 60000;
  const TG_BOT_USERNAME_RE = /^[A-Za-z0-9_]{5,64}$/;
  const POSE_KEYS = ["left", "center", "right"];
  const POSE_COPY = {
    idle: {
      prompt: "Look straight at the camera",
      sub: "Click Start when your face is in the frame.",
    },
    center: {
      prompt: "Look straight ahead",
      sub: "Hold steady for a moment",
    },
    left: {
      prompt: "Slowly turn slightly left",
      sub: "Keep your eyes on the screen",
    },
    right: {
      prompt: "Slowly turn slightly right",
      sub: "Keep your eyes on the screen",
    },
  };

  let currentStatus = null;
  let currentConfig = null;
  let activeTab = "guard";
  let previewVisible = true;
  let previewObjectUrl = null;
  let statusInFlight = false;
  let previewInFlight = false;
  let captureInFlight = false;
  let toastTimer = null;

  // Telegram Auto-Detect polling state
  let tgDetectTimer = null;
  let tgDetectInFlight = false;
  let tgDetectSessionId = 0;
  let tgDetectActiveContext = null;

  // Onboarding & Scan state
  let inOnboardingStep2 = false;
  let onboardingCameraStarted = false;
  let reenrollModalOpen = false;
  let scanRunning = false;
  let scanAbort = false;
  let scanCompleted = false;
  let modalAutoCloseTimer = null;

  // DOM refs: Views & Toast
  const toastEl = document.getElementById("toast");
  const onboardingView = document.getElementById("onboarding-view");
  const dashboardView = document.getElementById("dashboard-view");

  // Onboarding refs
  const stepPill1 = document.getElementById("step-pill-1");
  const stepPill2 = document.getElementById("step-pill-2");
  const onboardStep1 = document.getElementById("onboard-step-1");
  const onboardStep2 = document.getElementById("onboard-step-2");
  const onboardScanPrompt = document.getElementById("onboard-scan-prompt");
  const onboardScanSub = document.getElementById("onboard-scan-sub");
  const onboardFaceBadge = document.getElementById("onboard-face-badge");
  const onboardPreviewWrap = document.getElementById("onboard-preview-wrap");
  const onboardPreviewImg = document.getElementById("onboard-preview-img");
  const onboardPreviewPlaceholder = document.getElementById("onboard-preview-placeholder");
  const onboardPosePills = {
    left: document.getElementById("onboard-pose-left"),
    center: document.getElementById("onboard-pose-center"),
    right: document.getElementById("onboard-pose-right"),
  };
  const onboardYawZones = {
    left: document.getElementById("onboard-zone-left"),
    center: document.getElementById("onboard-zone-center"),
    right: document.getElementById("onboard-zone-right"),
  };
  const onboardYawDot = document.getElementById("onboard-yaw-dot");
  const onboardProgressTrack = document.getElementById("onboard-progress-track");
  const onboardProgressFill = document.getElementById("onboard-progress-fill");
  const onboardProgressLabel = document.getElementById("onboard-progress-label");
  const onboardStartScanBtn = document.getElementById("onboard-start-scan-btn");

  const onboardTgToken = document.getElementById("onboard-tg-token");
  const onboardTgChat = document.getElementById("onboard-tg-chat");
  const onboardTgDetectBtn = document.getElementById("onboard-tg-detect-btn");
  const onboardTgDetectBox = document.getElementById("onboard-tg-detect-box");
  const onboardTgTestBtn = document.getElementById("onboard-tg-test-btn");
  const onboardTgFeedback = document.getElementById("onboard-tg-feedback");
  const onboardSaveContinueBtn = document.getElementById("onboard-save-continue-btn");
  const onboardSkipBtn = document.getElementById("onboard-skip-btn");

  // Dashboard refs
  const statusPill = document.getElementById("status-pill");
  const armToggleBtn = document.getElementById("arm-toggle-btn");
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabPanels = {
    guard: document.getElementById("tab-guard"),
    snapshots: document.getElementById("tab-snapshots"),
    settings: document.getElementById("tab-settings"),
  };
  const snapshotsCountBadge = document.getElementById("snapshots-count-badge");

  const modeCards = document.querySelectorAll("[data-mode]");
  const walkAwayInline = document.getElementById("walk-away-inline");
  const walkAwayInput = document.getElementById("walk-away-input");

  const activeModeSummary = document.getElementById("active-mode-summary");
  const togglePreviewBtn = document.getElementById("toggle-preview-btn");
  const previewImg = document.getElementById("preview-img");
  const previewPlaceholder = document.getElementById("preview-placeholder");
  const previewPlaceholderText = document.getElementById("preview-placeholder-text");
  const metricCamera = document.getElementById("metric-camera");
  const metricStreak = document.getElementById("metric-streak");
  const metricLastLock = document.getElementById("metric-last-lock");
  const activityList = document.getElementById("activity-list");

  const snapshotsGrid = document.getElementById("snapshots-grid");
  const refreshSnapsBtn = document.getElementById("refresh-snaps-btn");
  const clearSnapsBtn = document.getElementById("clear-snaps-btn");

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
  const tgDetectBtn = document.getElementById("tg-detect-btn");
  const tgDetectBox = document.getElementById("tg-detect-box");
  const saveTgBtn = document.getElementById("save-tg-btn");
  const clearTgBtn = document.getElementById("clear-tg-btn");
  const testTgBtn = document.getElementById("test-tg-btn");
  const tgTestFeedback = document.getElementById("tg-test-feedback");

  const profileSummary = document.getElementById("profile-summary");
  const profileCountPill = document.getElementById("profile-count-pill");
  const openReenrollBtn = document.getElementById("open-reenroll-btn");
  const resetFaceBtn = document.getElementById("reset-face-btn");

  // Re-enroll modal refs
  const reenrollModal = document.getElementById("reenroll-modal");
  const closeReenrollBtn = document.getElementById("close-reenroll-btn");
  const cancelReenrollBtn = document.getElementById("cancel-reenroll-btn");
  const modalScanPrompt = document.getElementById("modal-scan-prompt");
  const modalScanSub = document.getElementById("modal-scan-sub");
  const modalFaceBadge = document.getElementById("modal-face-badge");
  const modalPreviewWrap = document.getElementById("modal-preview-wrap");
  const modalPreviewImg = document.getElementById("modal-preview-img");
  const modalPreviewPlaceholder = document.getElementById("modal-preview-placeholder");
  const modalPosePills = {
    left: document.getElementById("modal-pose-left"),
    center: document.getElementById("modal-pose-center"),
    right: document.getElementById("modal-pose-right"),
  };
  const modalYawZones = {
    left: document.getElementById("modal-zone-left"),
    center: document.getElementById("modal-zone-center"),
    right: document.getElementById("modal-zone-right"),
  };
  const modalYawDot = document.getElementById("modal-yaw-dot");
  const modalProgressTrack = document.getElementById("modal-progress-track");
  const modalProgressFill = document.getElementById("modal-progress-fill");
  const modalProgressLabel = document.getElementById("modal-progress-label");
  const modalStartScanBtn = document.getElementById("modal-start-scan-btn");
  const modalDoneBtn = document.getElementById("modal-done-btn");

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

  function sleepMs(ms) {
    return new Promise(function (resolve) {
      setTimeout(resolve, ms);
    });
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

  function setActiveTab(tabName) {
    if (tabName !== "settings") {
      stopTelegramDetect(false);
    }
    activeTab = tabName;
    tabBtns.forEach(function (btn) {
      const isSelected = btn.getAttribute("data-tab") === tabName;
      btn.classList.toggle("active", isSelected);
      btn.setAttribute("aria-selected", isSelected ? "true" : "false");
    });
    Object.keys(tabPanels).forEach(function (key) {
      tabPanels[key].classList.toggle("hidden", key !== tabName);
    });
    if (tabName === "snapshots") {
      refreshSnapshots();
    }
  }

  function getScanUI(mode) {
    if (mode === "onboarding") {
      return {
        promptEl: onboardScanPrompt,
        subEl: onboardScanSub,
        badgeEl: onboardFaceBadge,
        wrapEl: onboardPreviewWrap,
        imgEl: onboardPreviewImg,
        placeholderEl: onboardPreviewPlaceholder,
        posePills: onboardPosePills,
        yawZones: onboardYawZones,
        yawDotEl: onboardYawDot,
        trackEl: onboardProgressTrack,
        fillEl: onboardProgressFill,
        labelEl: onboardProgressLabel,
        startBtn: onboardStartScanBtn,
      };
    }
    return {
      promptEl: modalScanPrompt,
      subEl: modalScanSub,
      badgeEl: modalFaceBadge,
      wrapEl: modalPreviewWrap,
      imgEl: modalPreviewImg,
      placeholderEl: modalPreviewPlaceholder,
      posePills: modalPosePills,
      yawZones: modalYawZones,
      yawDotEl: modalYawDot,
      trackEl: modalProgressTrack,
      fillEl: modalProgressFill,
      labelEl: modalProgressLabel,
      startBtn: modalStartScanBtn,
    };
  }

  function setPoseHeadline(ui, poseKey) {
    const copy = POSE_COPY[poseKey] || POSE_COPY.idle;
    ui.promptEl.textContent = copy.prompt;
    ui.subEl.textContent = copy.sub;
  }

  function setScanProgress(ui, count, total) {
    const req = total || SCAN_TOTAL;
    const clamped = Math.max(0, Math.min(req, count));
    const pct = Math.round((clamped / req) * 100);
    ui.trackEl.setAttribute("aria-valuemax", String(req));
    ui.trackEl.setAttribute("aria-valuenow", String(clamped));
    ui.fillEl.style.width = pct + "%";
    ui.labelEl.textContent = clamped + " / " + req;
  }

  function resetPoseGauge(ui) {
    POSE_KEYS.forEach(function (pose) {
      const pill = ui.posePills[pose];
      const zone = ui.yawZones[pose];
      if (pill) {
        pill.className = "pose-pill pose-pending";
        const check = pill.querySelector(".pose-pill-check");
        if (check) {
          check.classList.add("hidden");
        }
      }
      if (zone) {
        zone.className = "yaw-zone yaw-zone-" + pose;
      }
    });
    ui.yawDotEl.className = "yaw-dot yaw-dot-hidden";
    ui.yawDotEl.style.left = "50%";
    setScanProgress(ui, 0, SCAN_TOTAL);
  }

  function renderPoseGauge(ui, enrollment, isScanning) {
    if (!enrollment) {
      return;
    }
    const poses = enrollment.poses || {};
    const targetPose = enrollment.target_pose || null;
    const livePose = enrollment.live_pose || null;
    const relYaw = enrollment.live_relative_yaw;
    const captured =
      typeof enrollment.captured_count === "number" ? enrollment.captured_count : 0;
    const required =
      typeof enrollment.required_count === "number" ? enrollment.required_count : SCAN_TOTAL;

    POSE_KEYS.forEach(function (pose) {
      const info = poses[pose] || { captured: 0, required: 2 };
      const done = info.captured >= info.required;
      const active = Boolean(isScanning) && targetPose === pose && !done;
      const pill = ui.posePills[pose];
      const zone = ui.yawZones[pose];

      if (pill) {
        let cls = "pose-pill ";
        if (done) {
          cls += "pose-done";
        } else if (active) {
          cls += info.captured > 0 ? "pose-active pose-partial" : "pose-active";
        } else {
          cls += "pose-pending";
        }
        pill.className = cls;
        const check = pill.querySelector(".pose-pill-check");
        if (check) {
          check.classList.toggle("hidden", !done);
        }
      }

      if (zone) {
        let zCls = "yaw-zone yaw-zone-" + pose;
        if (done) {
          zCls += " zone-done";
        } else if (active) {
          zCls += " zone-active";
        }
        zone.className = zCls;
      }
    });

    if (typeof relYaw === "number" && Number.isFinite(relYaw)) {
      const clamped = Math.max(-YAW_GAUGE_MAX, Math.min(YAW_GAUGE_MAX, relYaw));
      const pct = ((clamped + YAW_GAUGE_MAX) / (2 * YAW_GAUGE_MAX)) * 100;
      ui.yawDotEl.style.left = pct.toFixed(1) + "%";
      ui.yawDotEl.classList.remove("yaw-dot-hidden");
      const activeTarget = isScanning && targetPose ? targetPose : "center";
      ui.yawDotEl.classList.toggle("yaw-dot-ready", livePose === activeTarget);
    } else {
      ui.yawDotEl.classList.add("yaw-dot-hidden");
      ui.yawDotEl.classList.remove("yaw-dot-ready");
    }

    setScanProgress(ui, captured, required);
  }

  function pulsePreview(wrapEl) {
    wrapEl.classList.add("capture-pulse");
    setTimeout(function () {
      wrapEl.classList.remove("capture-pulse");
    }, 220);
  }

  function updateFaceBadge(badgeEl, faceCount) {
    if (faceCount === null || faceCount === undefined) {
      badgeEl.textContent = "Starting camera…";
      badgeEl.className = "face-badge badge-neutral";
    } else if (faceCount === 1) {
      badgeEl.textContent = "Face detected ✓";
      badgeEl.className = "face-badge badge-ok";
    } else if (faceCount === 0) {
      badgeEl.textContent = "Center your face";
      badgeEl.className = "face-badge badge-warn";
    } else if (typeof faceCount === "number" && faceCount > 1) {
      badgeEl.textContent = "Only 1 person in frame";
      badgeEl.className = "face-badge badge-err";
    } else {
      badgeEl.textContent = "Starting camera…";
      badgeEl.className = "face-badge badge-neutral";
    }
  }

  async function ensureOnboardingCameraStarted() {
    if (onboardingCameraStarted) {
      return;
    }
    onboardingCameraStarted = true;
    const ui = getScanUI("onboarding");
    resetPoseGauge(ui);
    setPoseHeadline(ui, "idle");
    ui.badgeEl.textContent = "Starting camera…";
    ui.badgeEl.className = "face-badge badge-neutral";
    ui.startBtn.disabled = false;
    ui.startBtn.textContent = "Start Face Scan";
    try {
      await apiRequest("POST", "/api/enrollment/start", {});
    } catch (err) {
      onboardingCameraStarted = false;
      ui.badgeEl.textContent = err.message;
      ui.badgeEl.className = "face-badge badge-err";
    }
  }

  function showOnboardingStep(stepNum) {
    if (stepNum === 1) {
      stopTelegramDetect(true);
      inOnboardingStep2 = false;
      stepPill1.className = "step-pill active";
      stepPill2.className = "step-pill";
      onboardStep1.classList.remove("hidden");
      onboardStep2.classList.add("hidden");
      ensureOnboardingCameraStarted();
    } else {
      inOnboardingStep2 = true;
      stepPill1.className = "step-pill done";
      stepPill2.className = "step-pill active";
      onboardStep1.classList.add("hidden");
      onboardStep2.classList.remove("hidden");
      if (currentConfig && currentConfig.tg_configured) {
        onboardSaveContinueBtn.textContent = "Continue to Dashboard";
      } else {
        onboardSaveContinueBtn.textContent = "Save & Open Dashboard";
      }
    }
  }

  function syncTopLevelView(st) {
    if (!st.enrolled) {
      onboardingView.classList.remove("hidden");
      dashboardView.classList.add("hidden");
      showOnboardingStep(1);
      return;
    }
    if (inOnboardingStep2) {
      onboardingView.classList.remove("hidden");
      dashboardView.classList.add("hidden");
      return;
    }
    onboardingCameraStarted = false;
    onboardingView.classList.add("hidden");
    dashboardView.classList.remove("hidden");
  }

  function renderStatus(st) {
    currentStatus = st;
    syncTopLevelView(st);

    const state = st.state || "disarmed";
    const pillMap = {
      armed: { text: "ARMED", cls: "pill pill-armed" },
      disarmed: { text: "DISARMED", cls: "pill pill-disarmed" },
      locked: { text: "LOCKED", cls: "pill pill-locked" },
      enrolling: { text: "SCANNING", cls: "pill pill-enrolling" },
      camera_error: { text: "CAMERA ERROR", cls: "pill pill-error" },
    };
    const pillInfo = pillMap[state] || pillMap.disarmed;
    statusPill.textContent = pillInfo.text;
    statusPill.className = pillInfo.cls;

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
    activeModeSummary.textContent =
      "Mode: " + modeLabel + " · Camera " + (st.camera_state || "idle");
    metricCamera.textContent = (st.camera_state || "idle").toUpperCase();
    metricStreak.textContent =
      String(st.unknown_streak || 0) + " / " + String(st.streak_limit || 2);
    metricLastLock.textContent = st.last_lock_reason
      ? st.last_lock_reason.replace("_", " ")
      : "None";

    modeCards.forEach(function (card) {
      const active = card.getAttribute("data-mode") === st.mode;
      card.classList.toggle("active", active);
      card.setAttribute("aria-pressed", active ? "true" : "false");
    });
    walkAwayInline.classList.toggle("hidden", st.mode !== "walk_away");

    if (st.tg_configured) {
      tgStatusPill.textContent = "Configured";
      tgStatusPill.className = "pill pill-armed";
    } else {
      tgStatusPill.textContent = "Off";
      tgStatusPill.className = "pill pill-muted";
    }

    if (st.enrolled) {
      profileCountPill.textContent = "Enrolled (" + st.encodings_count + " samples)";
      profileSummary.textContent =
        st.encodings_count + " local face encodings stored in ~/.face_lock/encodings.npz.";
    }

    // Live single-face status badge & yaw gauge during onboarding or re-enroll modal
    if (st.enrollment && st.enrollment.active) {
      const count = st.enrollment.live_face_count;
      if (!st.enrolled && !inOnboardingStep2) {
        renderPoseGauge(getScanUI("onboarding"), st.enrollment, scanRunning);
        if (!scanRunning) {
          updateFaceBadge(onboardFaceBadge, count);
        }
      } else if (reenrollModalOpen && !scanCompleted) {
        renderPoseGauge(getScanUI("modal"), st.enrollment, scanRunning);
        if (!scanRunning) {
          updateFaceBadge(modalFaceBadge, count);
        }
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
    currentConfig = cfg;
    toleranceSlider.value = String(cfg.tolerance);
    updateToleranceBadge();
    streakInput.value = String(cfg.streak_limit);
    surfStreakInput.value = String(cfg.shoulder_surf_streak);
    graceInput.value = String(cfg.owner_grace);
    cooldownInput.value = String(cfg.lock_cooldown);
    walkAwayInput.value = String(cfg.walk_away_seconds);

    tgChatInput.value = cfg.tg_chat_id || "";
    tgTokenInput.value = "";
    onboardTgChat.value = cfg.tg_chat_id || "";
    onboardTgToken.value = "";
    if (cfg.tg_token_set && cfg.tg_token_masked) {
      const ph = "Saved (" + cfg.tg_token_masked + ")";
      tgTokenInput.placeholder = ph;
      onboardTgToken.placeholder = ph;
      clearTgBtn.classList.remove("hidden");
    } else {
      tgTokenInput.placeholder = "123456789:ABCdef...";
      onboardTgToken.placeholder = "123456789:ABCdef...";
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

      if (list.length > 0) {
        snapshotsCountBadge.textContent = String(list.length);
        snapshotsCountBadge.classList.remove("hidden");
      } else {
        snapshotsCountBadge.classList.add("hidden");
      }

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

    let targetImg = previewImg;
    let targetPlaceholder = previewPlaceholder;
    let shouldFetch = false;

    if (currentStatus && !currentStatus.enrolled && !inOnboardingStep2) {
      targetImg = onboardPreviewImg;
      targetPlaceholder = onboardPreviewPlaceholder;
      shouldFetch = Boolean(currentStatus.enrolling);
    } else if (reenrollModalOpen && !scanCompleted) {
      targetImg = modalPreviewImg;
      targetPlaceholder = modalPreviewPlaceholder;
      shouldFetch = true;
    } else if (currentStatus && currentStatus.enrolled && !inOnboardingStep2 && activeTab === "guard") {
      if (!previewVisible) {
        previewImg.classList.add("hidden");
        previewPlaceholder.classList.remove("hidden");
        previewPlaceholderText.textContent = "Preview hidden.";
        return;
      }
      if (currentStatus.camera_state === "idle" || currentStatus.camera_state === "paused") {
        previewImg.classList.add("hidden");
        previewPlaceholder.classList.remove("hidden");
        previewPlaceholderText.textContent = currentStatus.paused_for_lock
          ? "Screen locked — camera paused until unlock."
          : "Camera idle — arm protection to start monitoring.";
        return;
      }
      shouldFetch = true;
    }

    if (!shouldFetch) {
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

  async function runGuidedScan(mode) {
    if (scanRunning || captureInFlight) {
      return;
    }
    const ui = getScanUI(mode);
    scanRunning = true;
    scanAbort = false;
    scanCompleted = false;
    ui.startBtn.disabled = true;
    ui.startBtn.textContent = "Scanning…";

    try {
      // Ensure enrollment session is active (e.g. if retrying after an error).
      if (!currentStatus || !currentStatus.enrolling) {
        const started = await apiRequest("POST", "/api/enrollment/start", {});
        renderPoseGauge(ui, started, true);
      }

      let activePose =
        (currentStatus && currentStatus.enrollment && currentStatus.enrollment.target_pose) ||
        "center";
      if (currentStatus && currentStatus.enrollment) {
        renderPoseGauge(ui, currentStatus.enrollment, true);
      }
      setPoseHeadline(ui, activePose);
      ui.badgeEl.textContent = "Hold steady…";
      ui.badgeEl.className = "face-badge badge-neutral";

      while (!scanAbort && activePose) {
        let res;
        captureInFlight = true;
        try {
          res = await apiRequest("POST", "/api/enrollment/capture", { angle: activePose });
        } catch (err) {
          if (!scanAbort) {
            showToast(err.message, true);
          }
          await sleepMs(SCAN_POLL_MS);
          continue;
        } finally {
          captureInFlight = false;
        }

        if (scanAbort) {
          return;
        }

        renderPoseGauge(ui, res, true);

        if (res.status === "ok") {
          if (res.accepted) {
            pulsePreview(ui.wrapEl);
          }
          if (res.all_captured || !res.target_pose) {
            activePose = null;
            break;
          }
          if (res.target_pose !== activePose) {
            // Calm single transition only when a pose zone finishes.
            activePose = res.target_pose;
            setPoseHeadline(ui, activePose);
            ui.badgeEl.textContent = "Pose captured ✓";
            ui.badgeEl.className = "face-badge badge-ok";
          } else {
            ui.badgeEl.textContent = "Hold steady…";
            ui.badgeEl.className = "face-badge badge-ok";
          }
        } else if (res.status === "wrong_pose") {
          // Stay calm — no red banner; guide smoothly with the live yaw dot & active zone.
          if (activePose === "center") {
            ui.badgeEl.textContent = "Look straight ahead";
          } else if (activePose === "left") {
            ui.badgeEl.textContent = "Turn slightly left into zone";
          } else {
            ui.badgeEl.textContent = "Turn slightly right into zone";
          }
          ui.badgeEl.className = "face-badge badge-neutral";
        } else if (res.status === "multiple_faces") {
          // Keep main headline untouched; update only the small status pill.
          ui.badgeEl.textContent = "Only 1 person in frame";
          ui.badgeEl.className = "face-badge badge-err";
        } else if (res.status === "no_face") {
          ui.badgeEl.textContent = "Turn slightly back — keep both eyes visible";
          ui.badgeEl.className = "face-badge badge-warn";
        } else {
          ui.badgeEl.textContent = "Hold steady…";
          ui.badgeEl.className = "face-badge badge-neutral";
        }

        await sleepMs(SCAN_POLL_MS);
      }

      if (scanAbort) {
        return;
      }

      ui.badgeEl.textContent = "Saving face profile…";
      ui.badgeEl.className = "face-badge badge-neutral";

      await apiRequest("POST", "/api/enrollment/complete", {});
      scanCompleted = true;

      if (mode === "onboarding") {
        onboardingCameraStarted = false;
        inOnboardingStep2 = true;
        await pollStatus();
        showOnboardingStep(2);
      } else {
        ui.promptEl.textContent = "Face Profile Updated ✓";
        ui.subEl.textContent = "Your new face encodings are active.";
        ui.badgeEl.textContent = "Ready to arm";
        ui.badgeEl.className = "face-badge badge-ok";
        modalStartScanBtn.classList.add("hidden");
        cancelReenrollBtn.classList.add("hidden");
        modalDoneBtn.classList.remove("hidden");
        await pollStatus();
        showToast("Face Profile Updated ✓", false);
        if (modalAutoCloseTimer) {
          clearTimeout(modalAutoCloseTimer);
        }
        modalAutoCloseTimer = setTimeout(function () {
          modalAutoCloseTimer = null;
          if (reenrollModalOpen && scanCompleted) {
            closeReenrollModal(false);
          }
        }, 900);
      }
    } catch (err) {
      if (!scanAbort) {
        showToast("Scan error: " + err.message, true);
        ui.startBtn.disabled = false;
        ui.startBtn.textContent = "Retry Face Scan";
      }
    } finally {
      scanRunning = false;
      captureInFlight = false;
    }
  }

  async function openReenrollModal() {
    if (modalAutoCloseTimer) {
      clearTimeout(modalAutoCloseTimer);
      modalAutoCloseTimer = null;
    }
    scanAbort = false;
    scanRunning = false;
    scanCompleted = false;
    const ui = getScanUI("modal");
    resetPoseGauge(ui);
    setPoseHeadline(ui, "idle");
    ui.badgeEl.textContent = "Starting camera…";
    ui.badgeEl.className = "face-badge badge-neutral";
    modalPreviewImg.classList.add("hidden");
    modalPreviewPlaceholder.classList.remove("hidden");
    modalStartScanBtn.classList.remove("hidden");
    modalStartScanBtn.disabled = false;
    modalStartScanBtn.textContent = "Start Face Scan";
    cancelReenrollBtn.classList.remove("hidden");
    modalDoneBtn.classList.add("hidden");

    reenrollModalOpen = true;
    reenrollModal.classList.remove("hidden");

    try {
      await apiRequest("POST", "/api/enrollment/start", {});
      await pollStatus();
    } catch (err) {
      reenrollModalOpen = false;
      reenrollModal.classList.add("hidden");
      showToast("Could not open camera: " + err.message, true);
    }
  }

  async function closeReenrollModal(sendCancel) {
    if (modalAutoCloseTimer) {
      clearTimeout(modalAutoCloseTimer);
      modalAutoCloseTimer = null;
    }
    scanAbort = true;
    scanRunning = false;
    reenrollModalOpen = false;
    reenrollModal.classList.add("hidden");
    if (sendCancel && !scanCompleted) {
      try {
        await apiRequest("POST", "/api/enrollment/cancel", {});
      } catch (_err) {
        // Ignore if already ended.
      }
    }
    await pollStatus();
  }

  function getTelegramUI(context) {
    if (context === "onboarding") {
      return {
        tokenInput: onboardTgToken,
        chatInput: onboardTgChat,
        detectBtn: onboardTgDetectBtn,
        detectBox: onboardTgDetectBox,
        testBtn: onboardTgTestBtn,
        feedbackEl: onboardTgFeedback,
      };
    }
    return {
      tokenInput: tgTokenInput,
      chatInput: tgChatInput,
      detectBtn: tgDetectBtn,
      detectBox: tgDetectBox,
      testBtn: testTgBtn,
      feedbackEl: tgTestFeedback,
    };
  }

  function clearTelegramDetectBox(boxEl) {
    if (!boxEl) {
      return;
    }
    boxEl.textContent = "";
    boxEl.className = "detect-box hidden";
  }

  function stopTelegramDetect(clearBox) {
    tgDetectSessionId += 1;
    if (tgDetectTimer) {
      clearTimeout(tgDetectTimer);
      tgDetectTimer = null;
    }
    const prevContext = tgDetectActiveContext;
    tgDetectActiveContext = null;
    tgDetectInFlight = false;
    ["onboarding", "settings"].forEach(function (ctx) {
      const ui = getTelegramUI(ctx);
      if (ui.detectBtn) {
        ui.detectBtn.disabled = false;
        ui.detectBtn.textContent = "Auto-Detect Chat ID";
      }
      if (clearBox && (prevContext === null || prevContext === ctx)) {
        clearTelegramDetectBox(ui.detectBox);
      }
    });
  }

  function renderTelegramDetectBox(ui, kind, opts) {
    const box = ui.detectBox;
    box.textContent = "";
    if (kind === "waiting") {
      box.className = "detect-box detect-waiting";
      const msg = document.createElement("span");
      msg.textContent =
        opts && opts.botUsername
          ? "Waiting for you to tap Start…"
          : (opts && opts.message) || "Open your bot in Telegram, tap Start, and send any message.";
      box.appendChild(msg);

      const actions = document.createElement("div");
      actions.className = "detect-actions";
      if (opts && opts.botUsername && TG_BOT_USERNAME_RE.test(opts.botUsername)) {
        const link = document.createElement("a");
        link.className = "btn btn-primary btn-sm detect-open-link";
        link.href = "https://t.me/" + opts.botUsername;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = "Open @" + opts.botUsername + " in Telegram";
        actions.appendChild(link);
      }
      const stopBtn = document.createElement("button");
      stopBtn.type = "button";
      stopBtn.className = "btn btn-ghost btn-sm";
      stopBtn.textContent = "Stop";
      stopBtn.addEventListener("click", function () {
        stopTelegramDetect(true);
      });
      actions.appendChild(stopBtn);
      box.appendChild(actions);
      return;
    }

    if (kind === "found") {
      box.className = "detect-box detect-ok";
      const label = opts && opts.chatLabel ? " (" + opts.chatLabel + ")" : "";
      box.textContent = "Chat ID detected ✓" + label;
      return;
    }

    box.className = "detect-box " + (kind === "warn" ? "detect-warn" : "detect-err");
    box.textContent = (opts && opts.message) || "Could not auto-detect Chat ID.";
  }

  async function startTelegramDetect(context) {
    stopTelegramDetect(false);
    const ui = getTelegramUI(context);
    const mySession = tgDetectSessionId;
    const deadline = Date.now() + TG_DETECT_TIMEOUT_MS;
    tgDetectActiveContext = context;
    ui.detectBtn.disabled = true;
    ui.detectBtn.textContent = "Checking…";
    ui.feedbackEl.textContent = "";
    ui.feedbackEl.className = "feedback-text";

    async function pollOnce() {
      if (mySession !== tgDetectSessionId || tgDetectInFlight) {
        return;
      }
      tgDetectInFlight = true;
      const payload = {};
      const rawToken = ui.tokenInput.value.trim();
      if (rawToken) {
        payload.tg_token = rawToken;
      }

      let res;
      try {
        res = await apiRequest("POST", "/api/telegram/detect", payload);
      } catch (err) {
        tgDetectInFlight = false;
        if (mySession !== tgDetectSessionId) {
          return;
        }
        stopTelegramDetect(false);
        renderTelegramDetectBox(ui, "error", { message: err.message });
        return;
      }
      tgDetectInFlight = false;

      if (mySession !== tgDetectSessionId) {
        return;
      }

      if (res.status === "found" && res.chat_id) {
        onboardTgChat.value = String(res.chat_id);
        tgChatInput.value = String(res.chat_id);
        stopTelegramDetect(false);
        renderTelegramDetectBox(ui, "found", { chatLabel: res.chat_label || "" });
        ui.testBtn.disabled = false;
        return;
      }

      if (res.status === "waiting_for_message") {
        ui.detectBtn.textContent = "Waiting…";
        renderTelegramDetectBox(ui, "waiting", {
          botUsername: res.bot_username || "",
          message: res.message || "",
        });
        if (Date.now() >= deadline) {
          stopTelegramDetect(false);
          renderTelegramDetectBox(ui, "warn", {
            message:
              "Timed out waiting for a message. Tap Start in your bot and click Auto-Detect Chat ID again.",
          });
          return;
        }
        tgDetectTimer = setTimeout(pollOnce, TG_DETECT_POLL_MS);
        return;
      }

      stopTelegramDetect(false);
      const kind = res.status === "missing_token" || res.status === "webhook_conflict" ? "warn" : "error";
      renderTelegramDetectBox(ui, kind, {
        message: res.message || "Could not auto-detect Chat ID.",
      });
    }

    await pollOnce();
  }

  async function runTelegramTest(context) {
    const ui = getTelegramUI(context);
    ui.testBtn.disabled = true;
    ui.testBtn.textContent = "Sending…";
    ui.feedbackEl.textContent = "";
    ui.feedbackEl.className = "feedback-text";
    try {
      const payload = {};
      const rawToken = ui.tokenInput.value.trim();
      const rawChat = ui.chatInput.value.trim();
      if (rawToken) {
        payload.tg_token = rawToken;
      }
      if (rawChat) {
        payload.tg_chat_id = rawChat;
      }
      await apiRequest("POST", "/api/telegram/test", payload);
      ui.feedbackEl.textContent = "Test alert delivered ✓";
      ui.feedbackEl.className = "feedback-text feedback-ok";
    } catch (err) {
      ui.feedbackEl.textContent = err.message;
      ui.feedbackEl.className = "feedback-text feedback-err";
    } finally {
      ui.testBtn.disabled = false;
      ui.testBtn.textContent = "Send Test Alert";
    }
  }

  // ================================================================
  // Event Listeners
  // ================================================================

  onboardStartScanBtn.addEventListener("click", function () {
    runGuidedScan("onboarding");
  });

  onboardTgDetectBtn.addEventListener("click", function () {
    startTelegramDetect("onboarding");
  });

  onboardTgTestBtn.addEventListener("click", function () {
    runTelegramTest("onboarding");
  });

  onboardSaveContinueBtn.addEventListener("click", async function () {
    stopTelegramDetect(false);
    onboardSaveContinueBtn.disabled = true;
    try {
      const payload = { tg_chat_id: onboardTgChat.value.trim() };
      const rawToken = onboardTgToken.value.trim();
      if (rawToken) {
        payload.tg_token = rawToken;
      }
      if (payload.tg_chat_id || payload.tg_token) {
        const cfg = await apiRequest("POST", "/api/config", payload);
        applyConfigToForm(cfg);
      }
      inOnboardingStep2 = false;
      await pollStatus();
      setActiveTab("guard");
      showToast("FaceLock is ready — click Arm Guard whenever you want protection.", false);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      onboardSaveContinueBtn.disabled = false;
    }
  });

  onboardSkipBtn.addEventListener("click", async function () {
    stopTelegramDetect(true);
    inOnboardingStep2 = false;
    await pollStatus();
    setActiveTab("guard");
  });

  tabBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      setActiveTab(btn.getAttribute("data-tab") || "guard");
    });
  });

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
    stopTelegramDetect(false);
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
    stopTelegramDetect(true);
    try {
      const cfg = await apiRequest("POST", "/api/config", { clear_tg_token: true });
      applyConfigToForm(cfg);
      await pollStatus();
      showToast("Telegram bot token cleared.", false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  tgDetectBtn.addEventListener("click", function () {
    startTelegramDetect("settings");
  });

  testTgBtn.addEventListener("click", function () {
    runTelegramTest("settings");
  });

  openReenrollBtn.addEventListener("click", openReenrollModal);
  closeReenrollBtn.addEventListener("click", function () {
    closeReenrollModal(true);
  });
  cancelReenrollBtn.addEventListener("click", function () {
    closeReenrollModal(true);
  });
  modalDoneBtn.addEventListener("click", function () {
    closeReenrollModal(false);
  });
  modalStartScanBtn.addEventListener("click", function () {
    runGuidedScan("modal");
  });

  resetFaceBtn.addEventListener("click", async function () {
    if (!window.confirm("Delete your saved face profile and return to Face Setup?")) {
      return;
    }
    stopTelegramDetect(true);
    try {
      await apiRequest("DELETE", "/api/enrollment");
      onboardingCameraStarted = false;
      inOnboardingStep2 = false;
      await pollStatus();
      showToast("Face profile deleted.", false);
    } catch (err) {
      showToast(err.message, true);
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
    const delayMs = currentStatus && currentStatus.enrolling ? 300 : 1500;
    setTimeout(async function () {
      await pollStatus();
      scheduleStatusPoll();
    }, delayMs);
  }

  function schedulePreviewPoll() {
    setTimeout(async function () {
      await pollPreview();
      schedulePreviewPoll();
    }, 350);
  }

  // Initial load & self-scheduling polling loops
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
