"use strict";

(function () {
  const csrfMeta = document.querySelector('meta[name="facelock-csrf"]');
  const CSRF_TOKEN = csrfMeta ? csrfMeta.getAttribute("content") || "" : "";

  const SUPPORTED_LANGS = ["en", "es", "de", "fr", "pt", "it"];

  // 3-Pose landmark-guided enrollment: Center (2x) -> Slight Left (2x) -> Slight Right (2x) = 6
  const SCAN_TOTAL = 6;
  const SCAN_POLL_MS = 350;
  const YAW_GAUGE_MAX = 0.25;
  const TG_DETECT_POLL_MS = 2500;
  const TG_DETECT_TIMEOUT_MS = 60000;
  const TG_BOT_USERNAME_RE = /^[A-Za-z0-9_]{5,64}$/;
  const POSE_KEYS = ["left", "center", "right"];

  const POSE_COPY_KEYS = {
    idle: { prompt: "enroll.prompt_idle", sub: "enroll.sub_idle" },
    center: { prompt: "enroll.prompt_center", sub: "enroll.sub_center" },
    left: { prompt: "enroll.prompt_left", sub: "enroll.sub_left" },
    right: { prompt: "enroll.prompt_right", sub: "enroll.sub_right" },
  };

  let translations = {};
  let currentLang = "en";
  let currentStatus = null;
  let currentConfig = null;
  let activeTab = "guard";
  let previewVisible = true;
  let previewObjectUrl = null;
  let statusInFlight = false;
  let previewInFlight = false;
  let captureInFlight = false;
  let toastTimer = null;

  // Telegram Auto-Detect & progressive disclosure state
  let tgDetectTimer = null;
  let tgDetectInFlight = false;
  let tgDetectSessionId = 0;
  let tgDetectActiveContext = null;
  let tgDetectPhase = "idle";
  let tgDetectWaitingOpts = null;
  const tgTestInFlight = { onboarding: false, settings: false };
  const tgManualOpen = { onboarding: false, settings: false };
  let tgDetectedMeta = { chatId: "", chatLabel: "" };

  // Camera selector state
  let availableCameras = [];
  let camerasLoaded = false;
  let camerasFetchInFlight = false;
  let cameraSwitchInFlight = false;
  let onboardingCameraFailed = false;

  // Snapshots gallery & lightbox state
  let snapshotsList = [];
  let lastRenderedSnapshotKeys = null;
  let snapshotsInFlight = false;
  let snapshotsInFlightPromise = null;
  let pendingSnapshotsRefresh = null;
  let snapshotsPollTimer = null;
  const selectedSnapshots = new Set();
  const deletingSnapshots = new Set();
  let bulkDeleteInFlight = false;
  let lightboxOpen = false;
  let lightboxIndex = -1;
  let lightboxFilename = "";
  let lightboxDeleteInFlight = false;

  // Onboarding & Scan state
  let activeTopLevelView = null;
  let inOnboardingStep2 = false;
  let onboardingCameraStarted = false;
  let reenrollModalOpen = false;
  let scanSessionId = 0;
  let scanRunning = false;
  let scanAbort = false;
  let scanCompleted = false;
  let activeScanPose = "idle";
  let modalAutoCloseTimer = null;

  // DOM refs: Views, Language selectors & Toast
  const toastEl = document.getElementById("toast");
  const onboardingView = document.getElementById("onboarding-view");
  const dashboardView = document.getElementById("dashboard-view");
  const onboardLangSelect = document.getElementById("onboard-lang-select");
  const settingsLangSelect = document.getElementById("settings-lang-select");

  // Onboarding refs
  const stepPill1 = document.getElementById("step-pill-1");
  const stepPill2 = document.getElementById("step-pill-2");
  const onboardStep1 = document.getElementById("onboard-step-1");
  const onboardStep2 = document.getElementById("onboard-step-2");
  const onboardScanPrompt = document.getElementById("onboard-scan-prompt");
  const onboardScanSub = document.getElementById("onboard-scan-sub");
  const onboardFaceBadge = document.getElementById("onboard-face-badge");
  const onboardCameraBar = document.getElementById("onboard-camera-bar");
  const onboardCameraSelect = document.getElementById("onboard-camera-select");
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
  const onboardTgConnected = document.getElementById("onboard-tg-connected");
  const onboardTgManualToggle = document.getElementById("onboard-tg-manual-toggle");
  const onboardTgManualPanel = document.getElementById("onboard-tg-manual-panel");
  const onboardTgTestRow = document.getElementById("onboard-tg-test-row");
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
  const monitorLegend = document.getElementById("monitor-legend");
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
  const snapsSelectionBar = document.getElementById("snaps-selection-bar");
  const snapsSelectedCount = document.getElementById("snaps-selected-count");
  const snapsSelectAllBtn = document.getElementById("snaps-select-all-btn");
  const snapsDeleteSelectedBtn = document.getElementById("snaps-delete-selected-btn");
  const snapsCancelSelectBtn = document.getElementById("snaps-cancel-select-btn");

  const snapshotLightbox = document.getElementById("snapshot-lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxTimestamp = document.getElementById("lightbox-timestamp");
  const lightboxCounter = document.getElementById("lightbox-counter");
  const lightboxPrevBtn = document.getElementById("lightbox-prev-btn");
  const lightboxNextBtn = document.getElementById("lightbox-next-btn");
  const lightboxDeleteBtn = document.getElementById("lightbox-delete-btn");
  const lightboxCloseBtn = document.getElementById("lightbox-close-btn");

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
  const tgConnected = document.getElementById("tg-connected");
  const tgManualToggle = document.getElementById("tg-manual-toggle");
  const tgManualPanel = document.getElementById("tg-manual-panel");
  const saveTgBtn = document.getElementById("save-tg-btn");
  const clearTgBtn = document.getElementById("clear-tg-btn");
  const testTgBtn = document.getElementById("test-tg-btn");
  const tgTestFeedback = document.getElementById("tg-test-feedback");

  const settingsCameraSelect = document.getElementById("settings-camera-select");
  const refreshCamerasBtn = document.getElementById("refresh-cameras-btn");
  const settingsCameraFeedback = document.getElementById("settings-camera-feedback");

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

  // ================================================================
  // i18n Helpers (strictly textContent / placeholder — zero innerHTML)
  // ================================================================

  function normalizeBrowserLang(raw) {
    if (!raw || typeof raw !== "string") {
      return "en";
    }
    const primary = raw.trim().toLowerCase().replace("_", "-").split("-")[0];
    return SUPPORTED_LANGS.indexOf(primary) >= 0 ? primary : "en";
  }

  function t(key, params) {
    let text = Object.prototype.hasOwnProperty.call(translations, key) ? translations[key] : key;
    if (params && typeof params === "object") {
      text = text.replace(/\{([A-Za-z0-9_]+)\}/g, function (match, name) {
        return Object.prototype.hasOwnProperty.call(params, name) ? String(params[name]) : match;
      });
    }
    return text;
  }

  function modeLabel(mode) {
    const key = "mode." + mode;
    return Object.prototype.hasOwnProperty.call(translations, key) ? t(key) : mode;
  }

  function cameraStateLabel(camState) {
    const key = "monitor.camera_" + (camState || "idle");
    return Object.prototype.hasOwnProperty.call(translations, key)
      ? t(key)
      : (camState || "idle").toUpperCase();
  }

  function lockReasonLabel(reason) {
    if (!reason) {
      return t("monitor.none");
    }
    const key = "monitor.reason_" + reason;
    return Object.prototype.hasOwnProperty.call(translations, key)
      ? t(key)
      : reason.replace("_", " ");
  }

  function applyStaticTranslations() {
    document.documentElement.lang = currentLang;
    document.title = t("app.title");

    document.querySelectorAll("[data-i18n]").forEach(function (el) {
      const key = el.getAttribute("data-i18n");
      if (key) {
        el.textContent = t(key);
      }
    });

    document.querySelectorAll("[data-i18n-placeholder]").forEach(function (el) {
      const key = el.getAttribute("data-i18n-placeholder");
      if (key) {
        el.placeholder = t(key);
      }
    });

    // Re-apply dynamic labels that depend on current state
    togglePreviewBtn.textContent = previewVisible
      ? t("monitor.hide_preview")
      : t("monitor.show_preview");
    updateToleranceBadge();

    if (currentConfig) {
      applyConfigPlaceholders(currentConfig);
    }
    if (currentStatus) {
      renderStatus(currentStatus);
    }
    if (scanRunning) {
      const mode = reenrollModalOpen ? "modal" : "onboarding";
      setPoseHeadline(getScanUI(mode), activeScanPose);
    }
    syncTelegramUI("onboarding");
    syncTelegramUI("settings");
    renderCameraSelectors();
    if (camerasFetchInFlight && refreshCamerasBtn) {
      refreshCamerasBtn.textContent = t("camera.refreshing");
    }
    syncLightboxControlLabels();
    renderSnapshotsGrid();
    if (lightboxOpen) {
      renderLightbox();
    }
    if (tgDetectActiveContext) {
      const activeUi = getTelegramUI(tgDetectActiveContext);
      if (tgDetectPhase === "checking") {
        renderTelegramDetectBox(activeUi, "checking", {});
      } else if (tgDetectPhase === "waiting") {
        renderTelegramDetectBox(activeUi, "waiting", tgDetectWaitingOpts || {});
      }
    }
  }

  async function loadLanguage(langCode, persist) {
    const normalized = normalizeBrowserLang(langCode);
    try {
      const data = await apiRequest("GET", "/api/i18n?lang=" + encodeURIComponent(normalized));
      currentLang = data.language || normalized;
      translations = data.translations || {};
      if (onboardLangSelect) {
        onboardLangSelect.value = currentLang;
      }
      if (settingsLangSelect) {
        settingsLangSelect.value = currentLang;
      }
      applyStaticTranslations();
    } catch (_err) {
      // Keep existing catalog on transient error.
    }

    if (persist) {
      try {
        const cfg = await apiRequest("POST", "/api/settings", { language: currentLang });
        currentConfig = cfg;
        showToast(t("settings.language_updated_toast"), false);
      } catch (err) {
        showToast(err.message, true);
      }
    }
  }

  // ================================================================
  // Utilities & HTTP
  // ================================================================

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
      const errMsg =
        (data.error_code && localizedTelegramError(data.error_code, data.error)) ||
        data.error ||
        "Request failed (" + resp.status + ")";
      const err = new Error(errMsg);
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  function localizedTelegramError(errorCode, fallbackMsg) {
    if (errorCode) {
      const map = {
        timeout: "tg.err_timeout",
        network: "tg.err_network",
        invalid_token: "tg.err_invalid_token",
        webhook_conflict: "tg.err_webhook_conflict",
        missing_token: "tg.err_missing_token",
        missing_creds: "tg.err_missing_creds",
        api_error: "tg.err_api",
      };
      const key = map[errorCode];
      if (key && Object.prototype.hasOwnProperty.call(translations, key)) {
        return t(key);
      }
    }
    return fallbackMsg || t("tg.detect_failed");
  }

  function formatToleranceLabel(val) {
    const num = Number(val);
    let label = t("settings.balanced");
    if (num <= 0.45) {
      label = t("settings.strict");
    } else if (num >= 0.57) {
      label = t("settings.lenient");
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
    if (tabName !== "snapshots" && lightboxOpen) {
      closeLightbox();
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
      refreshSnapshots({ showErrors: false });
    } else if (tabName === "settings" && !camerasLoaded) {
      fetchCameras(false, false);
    }
  }

  // ================================================================
  // Multi-Camera Selector Helpers
  // ================================================================

  function formatCameraOptionLabel(cam) {
    const rawName = cam && typeof cam.name === "string" ? cam.name : "";
    const genericMatch = /^Camera (\d+)(.*)$/.exec(rawName);
    if (genericMatch) {
      return t("camera.default_name", { n: Number(genericMatch[1]) }) + (genericMatch[2] || "");
    }
    if (rawName) {
      return rawName;
    }
    const idx = cam && typeof cam.index === "number" ? cam.index : 0;
    return t("camera.default_name", { n: idx + 1 });
  }

  function populateCameraSelect(selectEl, cameras, selectedIndex) {
    if (!selectEl) {
      return;
    }
    selectEl.textContent = "";
    if (!cameras.length) {
      const opt = document.createElement("option");
      if (camerasLoaded) {
        opt.value = "";
        opt.disabled = true;
        opt.textContent = t("camera.none_found");
      } else {
        opt.value = String(selectedIndex);
        opt.textContent = t("camera.default_name", { n: selectedIndex + 1 });
      }
      selectEl.appendChild(opt);
      return;
    }

    let hasSelected = false;
    cameras.forEach(function (cam) {
      const opt = document.createElement("option");
      opt.value = String(cam.index);
      opt.textContent = formatCameraOptionLabel(cam);
      if (cam.index === selectedIndex) {
        hasSelected = true;
      }
      selectEl.appendChild(opt);
    });

    if (!hasSelected) {
      const fallback = document.createElement("option");
      fallback.value = String(selectedIndex);
      fallback.textContent = t("camera.default_name", { n: selectedIndex + 1 });
      selectEl.appendChild(fallback);
    }
    selectEl.value = String(selectedIndex);
  }

  function renderCameraSelectors() {
    const selectedIndex =
      currentConfig && typeof currentConfig.camera_index === "number"
        ? currentConfig.camera_index
        : 0;
    populateCameraSelect(onboardCameraSelect, availableCameras, selectedIndex);
    populateCameraSelect(settingsCameraSelect, availableCameras, selectedIndex);

    if (onboardCameraBar) {
      const showOnboardBar = availableCameras.length > 1 || onboardingCameraFailed;
      onboardCameraBar.classList.toggle("hidden", !showOnboardBar);
    }
  }

  async function fetchCameras(refresh, showResultToast) {
    if (camerasFetchInFlight) {
      return;
    }
    camerasFetchInFlight = true;
    if (refresh && refreshCamerasBtn) {
      refreshCamerasBtn.disabled = true;
      refreshCamerasBtn.textContent = t("camera.refreshing");
    }
    if (refresh && settingsCameraFeedback) {
      settingsCameraFeedback.textContent = "";
      settingsCameraFeedback.className = "feedback-text";
    }
    try {
      const url = refresh ? "/api/cameras?refresh=1" : "/api/cameras";
      const data = await apiRequest("GET", url);
      availableCameras = Array.isArray(data.cameras) ? data.cameras : [];
      camerasLoaded = true;
      if (typeof data.selected_index === "number" && currentConfig) {
        currentConfig.camera_index = data.selected_index;
      }
      renderCameraSelectors();
      if (showResultToast) {
        showToast(t("camera.refreshed_toast", { count: availableCameras.length }), false);
      }
    } catch (err) {
      if (showResultToast) {
        showToast(t("camera.switch_error", { error: err.message }), true);
      }
    } finally {
      camerasFetchInFlight = false;
      if (refreshCamerasBtn) {
        refreshCamerasBtn.disabled = cameraSwitchInFlight;
        refreshCamerasBtn.textContent = t("camera.refresh");
      }
    }
  }

  async function handleCameraSwitch(selectEl, source) {
    if (cameraSwitchInFlight || !selectEl) {
      return;
    }
    const rawVal = selectEl.value;
    if (rawVal === "") {
      return;
    }
    const nextIndex = Number(rawVal);
    if (!Number.isInteger(nextIndex) || nextIndex < 0 || nextIndex > 15) {
      return;
    }

    cameraSwitchInFlight = true;
    if (onboardCameraSelect) {
      onboardCameraSelect.disabled = true;
    }
    if (settingsCameraSelect) {
      settingsCameraSelect.disabled = true;
    }
    if (refreshCamerasBtn) {
      refreshCamerasBtn.disabled = true;
    }

    if (source === "onboarding") {
      onboardingCameraFailed = false;
      scanSessionId += 1;
      scanAbort = true;
      scanRunning = false;
      captureInFlight = false;
      const ui = getScanUI("onboarding");
      resetPoseGauge(ui);
      setPoseHeadline(ui, "idle");
      ui.startBtn.disabled = false;
      ui.startBtn.textContent = t("onboarding.start_scan");
      onboardPreviewImg.classList.add("hidden");
      onboardPreviewPlaceholder.classList.remove("hidden");
      ui.badgeEl.textContent = t("camera.switching");
      ui.badgeEl.className = "face-badge badge-neutral";
    } else if (settingsCameraFeedback) {
      settingsCameraFeedback.textContent = t("camera.switching");
      settingsCameraFeedback.className = "feedback-text";
    }

    try {
      const cfg = await apiRequest("POST", "/api/settings", { camera_index: nextIndex });
      applyConfigToForm(cfg);
      if (source === "onboarding" && (!currentStatus || !currentStatus.enrolling)) {
        await apiRequest("POST", "/api/enrollment/start", {});
      }
      onboardingCameraFailed = false;
      if (source === "onboarding") {
        onboardingCameraStarted = true;
      }
      renderCameraSelectors();
      await pollStatus();
      await pollPreview();

      const matched = availableCameras.find(function (cam) {
        return cam.index === nextIndex;
      });
      const label = matched
        ? formatCameraOptionLabel(matched)
        : t("camera.default_name", { n: nextIndex + 1 });
      if (settingsCameraFeedback) {
        settingsCameraFeedback.textContent = "";
        settingsCameraFeedback.className = "feedback-text";
      }
      showToast(t("camera.switched_toast", { camera: label }), false);
    } catch (err) {
      if (source === "onboarding") {
        onboardingCameraFailed = true;
        onboardingCameraStarted = false;
        onboardFaceBadge.textContent = err.message;
        onboardFaceBadge.className = "face-badge badge-err";
      } else if (settingsCameraFeedback) {
        settingsCameraFeedback.textContent = err.message;
        settingsCameraFeedback.className = "feedback-text feedback-err";
      }
      showToast(t("camera.switch_error", { error: err.message }), true);
      renderCameraSelectors();
    } finally {
      cameraSwitchInFlight = false;
      if (onboardCameraSelect) {
        onboardCameraSelect.disabled = false;
      }
      if (settingsCameraSelect) {
        settingsCameraSelect.disabled = false;
      }
      if (refreshCamerasBtn) {
        refreshCamerasBtn.disabled = camerasFetchInFlight;
      }
    }
  }

  // ================================================================
  // 3-Zone Landmark Enrollment UI
  // ================================================================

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
    activeScanPose = poseKey || "idle";
    const keys = POSE_COPY_KEYS[activeScanPose] || POSE_COPY_KEYS.idle;
    ui.promptEl.textContent = t(keys.prompt);
    ui.subEl.textContent = t(keys.sub);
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
      badgeEl.textContent = t("enroll.badge_starting");
      badgeEl.className = "face-badge badge-neutral";
    } else if (faceCount === 1) {
      badgeEl.textContent = t("enroll.badge_detected");
      badgeEl.className = "face-badge badge-ok";
    } else if (faceCount === 0) {
      badgeEl.textContent = t("enroll.badge_center_face");
      badgeEl.className = "face-badge badge-warn";
    } else if (typeof faceCount === "number" && faceCount > 1) {
      badgeEl.textContent = t("enroll.badge_multi_face");
      badgeEl.className = "face-badge badge-err";
    } else {
      badgeEl.textContent = t("enroll.badge_starting");
      badgeEl.className = "face-badge badge-neutral";
    }
  }

  async function ensureOnboardingCameraStarted() {
    if (onboardingCameraStarted || onboardingCameraFailed || cameraSwitchInFlight) {
      return;
    }
    onboardingCameraStarted = true;
    const ui = getScanUI("onboarding");
    resetPoseGauge(ui);
    setPoseHeadline(ui, "idle");
    ui.badgeEl.textContent = t("enroll.badge_starting");
    ui.badgeEl.className = "face-badge badge-neutral";
    ui.startBtn.disabled = false;
    ui.startBtn.textContent = t("onboarding.start_scan");
    try {
      await apiRequest("POST", "/api/enrollment/start", {});
      onboardingCameraFailed = false;
      fetchCameras(false, false);
    } catch (err) {
      onboardingCameraStarted = false;
      onboardingCameraFailed = true;
      ui.badgeEl.textContent = err.message;
      ui.badgeEl.className = "face-badge badge-err";
      ui.startBtn.disabled = false;
      ui.startBtn.textContent = t("onboarding.retry_scan");
      renderCameraSelectors();
      fetchCameras(true, false);
    }
  }

  function showOnboardingStep(stepNum) {
    if (stepNum === 1) {
      activeTopLevelView = "onboarding_step1";
      stopTelegramDetect(true);
      inOnboardingStep2 = false;
      stepPill1.className = "step-pill active";
      stepPill2.className = "step-pill";
      onboardStep1.classList.remove("hidden");
      onboardStep2.classList.add("hidden");
      ensureOnboardingCameraStarted();
    } else {
      activeTopLevelView = "onboarding_step2";
      inOnboardingStep2 = true;
      tgManualOpen.onboarding = false;
      clearTelegramDetectBox(onboardTgDetectBox);
      onboardTgFeedback.textContent = "";
      onboardTgFeedback.className = "feedback-text";
      stepPill1.className = "step-pill done";
      stepPill2.className = "step-pill active";
      onboardStep1.classList.add("hidden");
      onboardStep2.classList.remove("hidden");
      syncTelegramUI("onboarding");
    }
  }

  function syncTopLevelView(st) {
    if (!st.enrolled) {
      onboardingView.classList.remove("hidden");
      dashboardView.classList.add("hidden");
      if (activeTopLevelView !== "onboarding_step1") {
        showOnboardingStep(1);
      }
      return;
    }
    if (inOnboardingStep2) {
      activeTopLevelView = "onboarding_step2";
      onboardingView.classList.remove("hidden");
      dashboardView.classList.add("hidden");
      return;
    }
    activeTopLevelView = "dashboard";
    onboardingCameraStarted = false;
    onboardingCameraFailed = false;
    onboardingView.classList.add("hidden");
    dashboardView.classList.remove("hidden");
  }

  function renderStatus(st) {
    currentStatus = st;
    syncTopLevelView(st);

    const state = st.state || "disarmed";
    const pillMap = {
      armed: { text: t("status.armed"), cls: "pill pill-armed" },
      disarmed: { text: t("status.disarmed"), cls: "pill pill-disarmed" },
      locked: { text: t("status.locked"), cls: "pill pill-locked" },
      enrolling: { text: t("status.enrolling"), cls: "pill pill-enrolling" },
      camera_error: { text: t("status.camera_error"), cls: "pill pill-error" },
    };
    const pillInfo = pillMap[state] || pillMap.disarmed;
    statusPill.textContent = pillInfo.text;
    statusPill.className = pillInfo.cls;

    const isActive = Boolean(st.armed || st.state === "camera_error");
    if (isActive) {
      armToggleBtn.textContent = t("action.stop_protection");
      armToggleBtn.className = "btn btn-danger";
      armToggleBtn.disabled = false;
    } else {
      armToggleBtn.textContent = t("action.start_protection");
      armToggleBtn.className = "btn btn-primary";
      armToggleBtn.disabled = Boolean(st.enrolling);
    }

    const activeCamLabel = cameraStateLabel(st.camera_state);
    activeModeSummary.textContent = t("monitor.summary", {
      mode: modeLabel(st.mode),
      camera: activeCamLabel,
    });
    metricCamera.textContent = activeCamLabel;
    metricStreak.textContent =
      String(st.unknown_streak || 0) + " / " + String(st.streak_limit || 2);
    metricLastLock.textContent = lockReasonLabel(st.last_lock_reason);

    // Show localized You / Unknown legend pill only when armed monitoring preview is active.
    const showLegend = Boolean(
      st.enrolled && st.camera_state === "active" && !st.paused_for_lock && previewVisible
    );
    monitorLegend.classList.toggle("hidden", !showLegend);

    modeCards.forEach(function (card) {
      const active = card.getAttribute("data-mode") === st.mode;
      card.classList.toggle("active", active);
      card.setAttribute("aria-pressed", active ? "true" : "false");
    });
    walkAwayInline.classList.toggle("hidden", st.mode !== "walk_away");

    if (st.tg_configured) {
      tgStatusPill.textContent = t("tg.status_configured");
      tgStatusPill.className = "pill pill-armed";
    } else {
      tgStatusPill.textContent = t("tg.status_off");
      tgStatusPill.className = "pill pill-muted";
    }

    if (st.enrolled) {
      profileCountPill.textContent = t("profile.enrolled_count", {
        count: st.encodings_count,
      });
      profileSummary.textContent = t("profile.summary_count", {
        count: st.encodings_count,
      });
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
      li.textContent = t("monitor.activity_empty");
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

  function applyConfigPlaceholders(cfg) {
    if (cfg.tg_token_set && cfg.tg_token_masked) {
      const ph = t("tg.bot_token_saved_placeholder", { masked: cfg.tg_token_masked });
      tgTokenInput.placeholder = ph;
      onboardTgToken.placeholder = ph;
      clearTgBtn.classList.remove("hidden");
    } else {
      const ph = t("tg.bot_token_placeholder");
      tgTokenInput.placeholder = ph;
      onboardTgToken.placeholder = ph;
      clearTgBtn.classList.add("hidden");
    }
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
    if (tgDetectedMeta.chatId && tgDetectedMeta.chatId !== (cfg.tg_chat_id || "")) {
      tgDetectedMeta = { chatId: "", chatLabel: "" };
    }
    applyConfigPlaceholders(cfg);
    syncTelegramUI("onboarding");
    syncTelegramUI("settings");
    renderCameraSelectors();
  }

  function formatSnapshotStamp(filename) {
    const m = /^intruder_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})_(\d{6})(?:_(\d{3}))?\.jpg$/.exec(
      filename
    );
    if (!m) {
      return filename;
    }
    return m[1] + "-" + m[2] + "-" + m[3] + " " + m[4] + ":" + m[5] + ":" + m[6];
  }

  function syncLightboxControlLabels() {
    if (lightboxPrevBtn) {
      const prevLabel = t("lightbox.previous");
      lightboxPrevBtn.setAttribute("aria-label", prevLabel);
      lightboxPrevBtn.title = prevLabel;
    }
    if (lightboxNextBtn) {
      const nextLabel = t("lightbox.next");
      lightboxNextBtn.setAttribute("aria-label", nextLabel);
      lightboxNextBtn.title = nextLabel;
    }
    if (lightboxCloseBtn) {
      const closeLabel = t("lightbox.close");
      lightboxCloseBtn.setAttribute("aria-label", closeLabel);
      lightboxCloseBtn.title = closeLabel;
    }
    if (lightboxDeleteBtn) {
      lightboxDeleteBtn.textContent = t("lightbox.delete");
    }
  }

  function updateSnapshotsBadge() {
    if (snapshotsList.length > 0) {
      snapshotsCountBadge.textContent = String(snapshotsList.length);
      snapshotsCountBadge.classList.remove("hidden");
    } else {
      snapshotsCountBadge.classList.add("hidden");
    }
    if (clearSnapsBtn) {
      clearSnapsBtn.disabled = snapshotsList.length === 0;
    }
  }

  function syncSelectionBar() {
    const count = selectedSnapshots.size;
    if (snapsSelectionBar) {
      snapsSelectionBar.classList.toggle("hidden", count === 0);
    }
    snapshotsGrid.classList.toggle("selection-mode", count > 0);
    if (count === 0) {
      return;
    }
    if (snapsSelectedCount) {
      snapsSelectedCount.textContent = t("snapshots.selected_count", { count: count });
    }
    if (snapsSelectAllBtn) {
      const allSelected = snapshotsList.length > 0 && count === snapshotsList.length;
      snapsSelectAllBtn.textContent = allSelected
        ? t("snapshots.deselect_all")
        : t("snapshots.select_all");
      snapsSelectAllBtn.disabled = bulkDeleteInFlight;
    }
    if (snapsDeleteSelectedBtn) {
      snapsDeleteSelectedBtn.textContent = t("snapshots.delete_selected", { count: count });
      snapsDeleteSelectedBtn.disabled = bulkDeleteInFlight;
    }
    if (snapsCancelSelectBtn) {
      snapsCancelSelectBtn.disabled = bulkDeleteInFlight;
    }
  }

  function renderLightbox() {
    if (!lightboxOpen) {
      return;
    }
    if (!snapshotsList.length || lightboxIndex < 0 || lightboxIndex >= snapshotsList.length) {
      closeLightbox();
      return;
    }
    const item = snapshotsList[lightboxIndex];
    lightboxFilename = item.filename;
    const stamp = formatSnapshotStamp(item.filename);

    lightboxImg.src = item.url;
    lightboxImg.alt = stamp;
    lightboxTimestamp.textContent = stamp;
    lightboxCounter.textContent = String(lightboxIndex + 1) + " / " + String(snapshotsList.length);

    const showNav = snapshotsList.length > 1;
    lightboxPrevBtn.classList.toggle("hidden", !showNav);
    lightboxNextBtn.classList.toggle("hidden", !showNav);
    lightboxPrevBtn.disabled = lightboxIndex <= 0;
    lightboxNextBtn.disabled = lightboxIndex >= snapshotsList.length - 1;
    lightboxDeleteBtn.disabled = lightboxDeleteInFlight || deletingSnapshots.has(item.filename);
    syncLightboxControlLabels();
  }

  function openLightbox(index) {
    if (index < 0 || index >= snapshotsList.length) {
      return;
    }
    lightboxOpen = true;
    lightboxIndex = index;
    lightboxFilename = snapshotsList[index].filename;
    snapshotLightbox.classList.remove("hidden");
    renderLightbox();
    if (lightboxCloseBtn) {
      lightboxCloseBtn.focus();
    }
  }

  function closeLightbox() {
    lightboxOpen = false;
    lightboxIndex = -1;
    lightboxFilename = "";
    snapshotLightbox.classList.add("hidden");
    lightboxImg.removeAttribute("src");
  }

  function stepLightbox(delta) {
    if (!lightboxOpen || snapshotsList.length <= 1) {
      return;
    }
    const next = lightboxIndex + delta;
    if (next < 0 || next >= snapshotsList.length) {
      return;
    }
    lightboxIndex = next;
    lightboxFilename = snapshotsList[next].filename;
    renderLightbox();
  }

  function snapshotKeysEqual(a, b) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) {
      return false;
    }
    for (let i = 0; i < a.length; i += 1) {
      if (a[i] !== b[i]) {
        return false;
      }
    }
    return true;
  }

  function renderSnapshotsGrid() {
    updateSnapshotsBadge();
    syncSelectionBar();
    lastRenderedSnapshotKeys = snapshotsList.map(function (item) {
      return item.filename;
    });

    snapshotsGrid.textContent = "";
    if (!snapshotsList.length) {
      const p = document.createElement("p");
      p.className = "empty-state";
      p.textContent = t("snapshots.empty");
      snapshotsGrid.appendChild(p);
      return;
    }

    const selectLabel = t("snapshots.select_one");
    const deleteLabel = t("snapshots.delete_one");
    const viewLabel = t("snapshots.view_one");

    snapshotsList.forEach(function (item, idx) {
      const isSelected = selectedSnapshots.has(item.filename);
      const stamp = formatSnapshotStamp(item.filename);

      const card = document.createElement("div");
      card.className = isSelected ? "snapshot-card selected" : "snapshot-card";

      // Top-left selection checkbox overlay
      const selectWrap = document.createElement("label");
      selectWrap.className = "snapshot-select-wrap";
      selectWrap.title = selectLabel;
      selectWrap.addEventListener("click", function (ev) {
        ev.stopPropagation();
      });

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.className = "snapshot-select-input";
      checkbox.checked = isSelected;
      checkbox.setAttribute("aria-label", selectLabel + " " + stamp);
      checkbox.addEventListener("click", function (ev) {
        ev.stopPropagation();
      });
      checkbox.addEventListener("change", function () {
        if (checkbox.checked) {
          selectedSnapshots.add(item.filename);
        } else {
          selectedSnapshots.delete(item.filename);
        }
        card.classList.toggle("selected", checkbox.checked);
        syncSelectionBar();
      });

      const checkIndicator = document.createElement("span");
      checkIndicator.className = "snapshot-check-indicator";
      checkIndicator.setAttribute("aria-hidden", "true");
      checkIndicator.textContent = "✓";

      selectWrap.appendChild(checkbox);
      selectWrap.appendChild(checkIndicator);

      // Top-right instant delete × button
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "snapshot-delete-btn";
      delBtn.textContent = "×";
      delBtn.title = deleteLabel;
      delBtn.setAttribute("aria-label", deleteLabel + " " + stamp);
      delBtn.disabled = deletingSnapshots.has(item.filename);
      delBtn.addEventListener("click", function (ev) {
        ev.stopPropagation();
        deleteSingleSnapshot(item.filename, delBtn);
      });

      // Clickable thumbnail button opening lightbox
      const thumbBtn = document.createElement("button");
      thumbBtn.type = "button";
      thumbBtn.className = "snapshot-thumb-btn";
      thumbBtn.setAttribute("aria-label", viewLabel + " " + stamp);
      thumbBtn.addEventListener("click", function () {
        openLightbox(idx);
      });

      const img = document.createElement("img");
      img.className = "snapshot-thumb";
      img.src = item.url;
      img.alt = stamp;
      img.loading = "lazy";
      thumbBtn.appendChild(img);

      const meta = document.createElement("div");
      meta.className = "snapshot-meta";
      meta.textContent = stamp;

      card.appendChild(selectWrap);
      card.appendChild(delBtn);
      card.appendChild(thumbBtn);
      card.appendChild(meta);
      snapshotsGrid.appendChild(card);
    });
  }

  async function deleteSingleSnapshot(filename, triggerBtn) {
    if (!filename || deletingSnapshots.has(filename)) {
      return;
    }
    deletingSnapshots.add(filename);
    if (triggerBtn) {
      triggerBtn.disabled = true;
    }
    const wasLightboxActive = lightboxOpen && lightboxFilename === filename;
    if (wasLightboxActive) {
      lightboxDeleteInFlight = true;
      renderLightbox();
    }

    try {
      await apiRequest("DELETE", "/api/snapshots/" + encodeURIComponent(filename));
      selectedSnapshots.delete(filename);
      const removedIdx = snapshotsList.findIndex(function (item) {
        return item.filename === filename;
      });
      if (removedIdx >= 0) {
        snapshotsList.splice(removedIdx, 1);
      }

      if (lightboxOpen) {
        if (!snapshotsList.length) {
          closeLightbox();
        } else if (wasLightboxActive) {
          lightboxIndex = Math.min(Math.max(0, removedIdx), snapshotsList.length - 1);
          lightboxFilename = snapshotsList[lightboxIndex].filename;
        } else {
          const foundIdx = snapshotsList.findIndex(function (item) {
            return item.filename === lightboxFilename;
          });
          if (foundIdx >= 0) {
            lightboxIndex = foundIdx;
          } else {
            lightboxIndex = Math.min(lightboxIndex, snapshotsList.length - 1);
            lightboxFilename = snapshotsList[lightboxIndex].filename;
          }
        }
      }

      renderSnapshotsGrid();
      if (lightboxOpen) {
        renderLightbox();
      }
      showToast(t("snapshots.deleted_one_toast"), false);
    } catch (err) {
      showToast(t("snapshots.delete_error", { error: err.message }), true);
    } finally {
      deletingSnapshots.delete(filename);
      if (wasLightboxActive) {
        lightboxDeleteInFlight = false;
      }
      if (triggerBtn && document.body.contains(triggerBtn)) {
        triggerBtn.disabled = false;
      }
      if (lightboxOpen) {
        renderLightbox();
      }
    }
  }

  async function deleteSelectedSnapshots() {
    if (bulkDeleteInFlight || selectedSnapshots.size === 0) {
      return;
    }
    const filenames = Array.from(selectedSnapshots);
    bulkDeleteInFlight = true;
    syncSelectionBar();
    try {
      const res = await apiRequest("POST", "/api/snapshots/delete", { filenames: filenames });
      selectedSnapshots.clear();
      await refreshSnapshots({ showErrors: true, forceRender: true });
      showToast(t("snapshots.deleted_bulk_toast", { count: res.deleted_count || 0 }), false);
    } catch (err) {
      showToast(t("snapshots.delete_error", { error: err.message }), true);
    } finally {
      bulkDeleteInFlight = false;
      syncSelectionBar();
    }
  }

  async function refreshSnapshots(opts) {
    const showErrors = Boolean(opts && opts.showErrors);
    const background = Boolean(opts && opts.background);
    const forceRender = Boolean(opts && opts.forceRender);
    if (background && document.hidden) {
      return;
    }
    if (snapshotsInFlight) {
      if (!pendingSnapshotsRefresh) {
        pendingSnapshotsRefresh = {
          showErrors: showErrors,
          background: background,
          forceRender: forceRender,
        };
      } else {
        pendingSnapshotsRefresh.showErrors =
          pendingSnapshotsRefresh.showErrors || showErrors;
        pendingSnapshotsRefresh.forceRender =
          pendingSnapshotsRefresh.forceRender || forceRender;
        pendingSnapshotsRefresh.background =
          pendingSnapshotsRefresh.background && background;
      }
      if (snapshotsInFlightPromise) {
        await snapshotsInFlightPromise;
      }
      return;
    }
    snapshotsInFlight = true;
    const runPromise = (async function () {
      let currentOpts = {
        showErrors: showErrors,
        background: background,
        forceRender: forceRender,
      };
      try {
        while (currentOpts) {
          if (!(currentOpts.background && document.hidden)) {
            try {
              const data = await apiRequest("GET", "/api/snapshots");
              const list = Array.isArray(data.snapshots) ? data.snapshots : [];
              const nextKeys = list.map(function (item) {
                return item.filename;
              });
              const unchanged = snapshotKeysEqual(lastRenderedSnapshotKeys, nextKeys);
              snapshotsList = list;

              // Prune selection entries that no longer exist on disk.
              const validSet = new Set(nextKeys);
              Array.from(selectedSnapshots).forEach(function (name) {
                if (!validSet.has(name)) {
                  selectedSnapshots.delete(name);
                }
              });

              // Keep lightbox synchronized across background refreshes.
              if (lightboxOpen) {
                if (!snapshotsList.length) {
                  closeLightbox();
                } else {
                  const matchIdx = snapshotsList.findIndex(function (item) {
                    return item.filename === lightboxFilename;
                  });
                  if (matchIdx >= 0) {
                    lightboxIndex = matchIdx;
                  } else {
                    lightboxIndex = Math.min(Math.max(0, lightboxIndex), snapshotsList.length - 1);
                    lightboxFilename = snapshotsList[lightboxIndex].filename;
                  }
                  if (!unchanged || currentOpts.forceRender) {
                    renderLightbox();
                  }
                }
              }

              if (unchanged && !currentOpts.forceRender) {
                updateSnapshotsBadge();
                syncSelectionBar();
              } else {
                renderSnapshotsGrid();
              }
            } catch (err) {
              if (currentOpts.showErrors) {
                showToast(t("snapshots.load_error", { error: err.message }), true);
              }
            }
          }
          currentOpts = pendingSnapshotsRefresh;
          pendingSnapshotsRefresh = null;
        }
      } finally {
        snapshotsInFlight = false;
        snapshotsInFlightPromise = null;
      }
    })();
    snapshotsInFlightPromise = runPromise;
    await runPromise;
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
        previewPlaceholderText.textContent = t("monitor.preview_hidden");
        monitorLegend.classList.add("hidden");
        return;
      }
      if (
        currentStatus.camera_state === "idle" ||
        currentStatus.camera_state === "paused" ||
        currentStatus.camera_state === "error"
      ) {
        previewImg.classList.add("hidden");
        previewPlaceholder.classList.remove("hidden");
        if (currentStatus.paused_for_lock) {
          previewPlaceholderText.textContent = t("monitor.preview_locked");
        } else if (currentStatus.camera_state === "error") {
          previewPlaceholderText.textContent = t("status.camera_error");
        } else {
          previewPlaceholderText.textContent = t("monitor.preview_idle");
        }
        monitorLegend.classList.add("hidden");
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
    if (scanRunning) {
      return;
    }
    const ui = getScanUI(mode);
    scanSessionId += 1;
    const mySession = scanSessionId;
    scanRunning = true;
    scanAbort = false;
    scanCompleted = false;
    ui.startBtn.disabled = true;
    ui.startBtn.textContent = t("onboarding.scanning");

    try {
      if (!currentStatus || !currentStatus.enrolling) {
        if (mode === "onboarding") {
          onboardingCameraFailed = false;
        }
        const started = await apiRequest("POST", "/api/enrollment/start", {});
        if (scanAbort || mySession !== scanSessionId) {
          return;
        }
        if (mode === "onboarding") {
          onboardingCameraStarted = true;
          onboardingCameraFailed = false;
        }
        renderPoseGauge(ui, started, true);
      }

      let activePose =
        (currentStatus && currentStatus.enrollment && currentStatus.enrollment.target_pose) ||
        "center";
      if (currentStatus && currentStatus.enrollment) {
        renderPoseGauge(ui, currentStatus.enrollment, true);
      }
      setPoseHeadline(ui, activePose);
      ui.badgeEl.textContent = t("enroll.badge_hold_steady");
      ui.badgeEl.className = "face-badge badge-neutral";

      while (!scanAbort && mySession === scanSessionId && activePose) {
        let res;
        captureInFlight = true;
        try {
          res = await apiRequest("POST", "/api/enrollment/capture", { angle: activePose });
        } catch (err) {
          if (scanAbort || mySession !== scanSessionId) {
            return;
          }
          const httpStatus = err && typeof err.status === "number" ? err.status : 0;
          if (httpStatus === 403 || httpStatus === 409 || httpStatus === 503) {
            if (httpStatus === 409 && currentStatus) {
              currentStatus.enrolling = false;
            }
            if (mode === "onboarding" && httpStatus === 503) {
              onboardingCameraStarted = false;
              onboardingCameraFailed = true;
              renderCameraSelectors();
            }
            ui.badgeEl.textContent = err.message;
            ui.badgeEl.className = "face-badge badge-err";
            showToast(t("enroll.scan_error", { error: err.message }), true);
            ui.startBtn.disabled = false;
            ui.startBtn.textContent = t("onboarding.retry_scan");
            return;
          }
          showToast(err.message, true);
          await sleepMs(SCAN_POLL_MS);
          if (scanAbort || mySession !== scanSessionId) {
            return;
          }
          continue;
        } finally {
          if (mySession === scanSessionId) {
            captureInFlight = false;
          }
        }

        if (scanAbort || mySession !== scanSessionId) {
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
            activePose = res.target_pose;
            setPoseHeadline(ui, activePose);
            ui.badgeEl.textContent = t("enroll.badge_pose_captured");
            ui.badgeEl.className = "face-badge badge-ok";
          } else {
            ui.badgeEl.textContent = t("enroll.badge_hold_steady");
            ui.badgeEl.className = "face-badge badge-ok";
          }
        } else if (res.status === "wrong_pose") {
          if (activePose === "center") {
            ui.badgeEl.textContent = t("enroll.badge_look_center");
          } else if (activePose === "left") {
            ui.badgeEl.textContent = t("enroll.badge_turn_left");
          } else {
            ui.badgeEl.textContent = t("enroll.badge_turn_right");
          }
          ui.badgeEl.className = "face-badge badge-neutral";
        } else if (res.status === "multiple_faces") {
          ui.badgeEl.textContent = t("enroll.badge_multi_face");
          ui.badgeEl.className = "face-badge badge-err";
        } else if (res.status === "no_face") {
          ui.badgeEl.textContent = t("enroll.badge_no_face");
          ui.badgeEl.className = "face-badge badge-warn";
        } else {
          ui.badgeEl.textContent = t("enroll.badge_hold_steady");
          ui.badgeEl.className = "face-badge badge-neutral";
        }

        await sleepMs(SCAN_POLL_MS);
        if (scanAbort || mySession !== scanSessionId) {
          return;
        }
      }

      if (scanAbort || mySession !== scanSessionId) {
        return;
      }

      ui.badgeEl.textContent = t("enroll.badge_saving");
      ui.badgeEl.className = "face-badge badge-neutral";

      await apiRequest("POST", "/api/enrollment/complete", {});
      if (scanAbort || mySession !== scanSessionId) {
        return;
      }
      scanCompleted = true;

      if (mode === "onboarding") {
        onboardingCameraStarted = false;
        inOnboardingStep2 = true;
        await pollStatus();
        showOnboardingStep(2);
      } else {
        ui.promptEl.textContent = t("enroll.updated_title");
        ui.subEl.textContent = t("enroll.updated_sub");
        ui.badgeEl.textContent = t("enroll.ready_to_start");
        ui.badgeEl.className = "face-badge badge-ok";
        modalStartScanBtn.classList.add("hidden");
        cancelReenrollBtn.classList.add("hidden");
        modalDoneBtn.classList.remove("hidden");
        await pollStatus();
        showToast(t("enroll.updated_title"), false);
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
      if (!scanAbort && mySession === scanSessionId) {
        if (mode === "onboarding" && (!currentStatus || !currentStatus.enrolling)) {
          onboardingCameraStarted = false;
          onboardingCameraFailed = true;
          ui.badgeEl.textContent = err.message;
          ui.badgeEl.className = "face-badge badge-err";
          renderCameraSelectors();
        }
        showToast(t("enroll.scan_error", { error: err.message }), true);
        ui.startBtn.disabled = false;
        ui.startBtn.textContent = t("onboarding.retry_scan");
      }
    } finally {
      if (mySession === scanSessionId) {
        scanRunning = false;
        captureInFlight = false;
      }
    }
  }

  async function openReenrollModal() {
    if (modalAutoCloseTimer) {
      clearTimeout(modalAutoCloseTimer);
      modalAutoCloseTimer = null;
    }
    scanSessionId += 1;
    const openSession = scanSessionId;
    scanAbort = false;
    scanRunning = false;
    captureInFlight = false;
    scanCompleted = false;
    const ui = getScanUI("modal");
    resetPoseGauge(ui);
    setPoseHeadline(ui, "idle");
    ui.badgeEl.textContent = t("enroll.badge_starting");
    ui.badgeEl.className = "face-badge badge-neutral";
    modalPreviewImg.classList.add("hidden");
    modalPreviewPlaceholder.classList.remove("hidden");
    modalStartScanBtn.classList.remove("hidden");
    modalStartScanBtn.disabled = false;
    modalStartScanBtn.textContent = t("onboarding.start_scan");
    cancelReenrollBtn.classList.remove("hidden");
    modalDoneBtn.classList.add("hidden");

    reenrollModalOpen = true;
    reenrollModal.classList.remove("hidden");

    try {
      await apiRequest("POST", "/api/enrollment/start", {});
      if (openSession !== scanSessionId || !reenrollModalOpen) {
        return;
      }
      await pollStatus();
    } catch (err) {
      if (openSession !== scanSessionId) {
        return;
      }
      reenrollModalOpen = false;
      reenrollModal.classList.add("hidden");
      showToast(t("enroll.camera_open_error", { error: err.message }), true);
    }
  }

  async function closeReenrollModal(sendCancel) {
    if (modalAutoCloseTimer) {
      clearTimeout(modalAutoCloseTimer);
      modalAutoCloseTimer = null;
    }
    scanSessionId += 1;
    scanAbort = true;
    scanRunning = false;
    captureInFlight = false;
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

  // ================================================================
  // Telegram Progressive Disclosure, Auto-Detect & Live Test Helpers
  // ================================================================

  function getTelegramUI(context) {
    if (context === "onboarding") {
      return {
        context: "onboarding",
        tokenInput: onboardTgToken,
        chatInput: onboardTgChat,
        detectBtn: onboardTgDetectBtn,
        detectBox: onboardTgDetectBox,
        connectedEl: onboardTgConnected,
        manualToggleBtn: onboardTgManualToggle,
        manualPanel: onboardTgManualPanel,
        testRow: onboardTgTestRow,
        testBtn: onboardTgTestBtn,
        feedbackEl: onboardTgFeedback,
        saveBtn: onboardSaveContinueBtn,
      };
    }
    return {
      context: "settings",
      tokenInput: tgTokenInput,
      chatInput: tgChatInput,
      detectBtn: tgDetectBtn,
      detectBox: tgDetectBox,
      connectedEl: tgConnected,
      manualToggleBtn: tgManualToggle,
      manualPanel: tgManualPanel,
      testRow: null,
      testBtn: testTgBtn,
      feedbackEl: tgTestFeedback,
      saveBtn: saveTgBtn,
    };
  }

  function clearTelegramDetectBox(boxEl) {
    if (!boxEl) {
      return;
    }
    boxEl.textContent = "";
    boxEl.className = "detect-box hidden";
  }

  function syncTelegramUI(context) {
    const ui = getTelegramUI(context);
    const rawToken = ui.tokenInput.value.trim();
    const rawChat = ui.chatInput.value.trim();
    const savedTokenSet = Boolean(currentConfig && currentConfig.tg_token_set);
    const savedChatId = (currentConfig && currentConfig.tg_chat_id) || "";
    const hasToken = Boolean(rawToken || savedTokenSet);
    const hasChat = Boolean(rawChat);
    const isDetecting = tgDetectActiveContext === context;
    const isTesting = Boolean(tgTestInFlight[context]);
    const isManualOpen = Boolean(tgManualOpen[context]);

    // 1. Prominent full-width Auto-Detect Chat ID button
    if (isDetecting) {
      ui.detectBtn.disabled = true;
      ui.detectBtn.className = "btn btn-secondary btn-full";
      ui.detectBtn.textContent =
        tgDetectPhase === "waiting" ? t("tg.detect_waiting_btn") : t("tg.detect_checking");
    } else if (!hasToken) {
      ui.detectBtn.disabled = true;
      ui.detectBtn.className = "btn btn-secondary btn-full";
      ui.detectBtn.textContent = t("tg.detect_btn");
    } else if (!hasChat) {
      ui.detectBtn.disabled = false;
      ui.detectBtn.className = "btn btn-primary btn-full";
      ui.detectBtn.textContent = t("tg.detect_btn");
    } else {
      ui.detectBtn.disabled = false;
      ui.detectBtn.className = "btn btn-secondary btn-full";
      ui.detectBtn.textContent = t("tg.redetect_btn");
    }

    // 2. Green connected summary pill/card
    const showConnected =
      !isDetecting && (context === "onboarding" ? hasToken && hasChat : hasChat);
    if (showConnected) {
      const label = tgDetectedMeta.chatId === rawChat ? tgDetectedMeta.chatLabel : "";
      ui.connectedEl.textContent = label
        ? t("tg.chat_connected_label", { chat_id: rawChat, label: label })
        : t("tg.chat_connected", { chat_id: rawChat });
      ui.connectedEl.classList.remove("hidden");
    } else {
      ui.connectedEl.textContent = "";
      ui.connectedEl.classList.add("hidden");
    }

    // 3. Collapsible manual Chat ID disclosure
    ui.manualPanel.classList.toggle("hidden", !isManualOpen);
    ui.manualToggleBtn.setAttribute("aria-expanded", isManualOpen ? "true" : "false");
    if (isManualOpen) {
      ui.manualToggleBtn.textContent = t("tg.manual_toggle_hide");
    } else if (hasChat) {
      ui.manualToggleBtn.textContent = t("tg.manual_toggle_edit");
    } else {
      ui.manualToggleBtn.textContent = t("tg.manual_toggle_show");
    }

    // 4. Context-specific primary CTA & Send Test Alert
    if (context === "onboarding") {
      const ready = hasToken && hasChat && !isDetecting;
      if (ui.testRow) {
        ui.testRow.classList.toggle("hidden", !ready);
      }
      ui.testBtn.disabled = !ready || isTesting;
      ui.testBtn.textContent = isTesting ? t("tg.sending") : t("tg.send_test");

      ui.saveBtn.disabled = !ready;
      ui.saveBtn.className = ready ? "btn btn-primary btn-cta" : "btn btn-secondary btn-cta";
      const unchangedSaved = Boolean(
        currentConfig && currentConfig.tg_configured && !rawToken && rawChat === savedChatId
      );
      ui.saveBtn.textContent = unchangedSaved
        ? t("onboarding.continue_dashboard")
        : t("onboarding.save_continue");
    } else {
      const canTest = hasToken && hasChat && !isDetecting;
      const isDirty = Boolean(rawToken) || rawChat !== savedChatId;

      ui.testBtn.disabled = !canTest || isTesting;
      ui.testBtn.textContent = isTesting ? t("tg.sending") : t("tg.send_test");

      if (canTest && isDirty) {
        ui.saveBtn.className = "btn btn-primary";
        ui.testBtn.className = "btn btn-secondary";
      } else if (canTest && !isDirty) {
        ui.saveBtn.className = "btn btn-secondary";
        ui.testBtn.className = "btn btn-primary";
      } else {
        ui.saveBtn.className = "btn btn-secondary";
        ui.testBtn.className = "btn btn-secondary";
      }
    }
  }

  function stopTelegramDetect(clearBox) {
    tgDetectSessionId += 1;
    if (tgDetectTimer) {
      clearTimeout(tgDetectTimer);
      tgDetectTimer = null;
    }
    const prevContext = tgDetectActiveContext;
    tgDetectActiveContext = null;
    tgDetectPhase = "idle";
    tgDetectWaitingOpts = null;
    tgDetectInFlight = false;
    ["onboarding", "settings"].forEach(function (ctx) {
      const ui = getTelegramUI(ctx);
      if (clearBox && (prevContext === null || prevContext === ctx)) {
        clearTelegramDetectBox(ui.detectBox);
      }
      syncTelegramUI(ctx);
    });
  }

  function renderTelegramDetectBox(ui, kind, opts) {
    const box = ui.detectBox;
    box.textContent = "";
    if (kind === "checking" || kind === "waiting") {
      box.className = "detect-box detect-waiting";

      const statusRow = document.createElement("div");
      statusRow.className = "detect-status-row";

      const spinner = document.createElement("span");
      spinner.className = "detect-spinner";
      spinner.setAttribute("aria-hidden", "true");
      statusRow.appendChild(spinner);

      const msg = document.createElement("span");
      if (kind === "checking") {
        msg.textContent = t("tg.detect_checking");
      } else {
        msg.textContent =
          opts && opts.botUsername
            ? t("tg.detect_waiting_msg")
            : (opts && opts.message) || t("tg.waiting_for_message");
      }
      statusRow.appendChild(msg);
      box.appendChild(statusRow);

      const actions = document.createElement("div");
      actions.className = "detect-actions";
      if (
        kind === "waiting" &&
        opts &&
        opts.botUsername &&
        TG_BOT_USERNAME_RE.test(opts.botUsername)
      ) {
        const link = document.createElement("a");
        link.className = "btn btn-primary btn-sm detect-open-link";
        link.href = "https://t.me/" + opts.botUsername;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = t("tg.detect_open_bot", { username: opts.botUsername });
        actions.appendChild(link);
      }
      const stopBtn = document.createElement("button");
      stopBtn.type = "button";
      stopBtn.className = "btn btn-ghost btn-sm";
      stopBtn.textContent = t("tg.detect_stop");
      stopBtn.addEventListener("click", function () {
        stopTelegramDetect(true);
      });
      actions.appendChild(stopBtn);
      box.appendChild(actions);
      return;
    }

    box.className = "detect-box " + (kind === "warn" ? "detect-warn" : "detect-err");
    box.textContent = (opts && opts.message) || t("tg.detect_failed");
  }

  async function startTelegramDetect(context) {
    stopTelegramDetect(false);
    const ui = getTelegramUI(context);
    const mySession = tgDetectSessionId;
    const deadline = Date.now() + TG_DETECT_TIMEOUT_MS;
    tgDetectActiveContext = context;
    tgDetectPhase = "checking";
    tgDetectWaitingOpts = null;
    ui.feedbackEl.textContent = "";
    ui.feedbackEl.className = "feedback-text";
    syncTelegramUI(context);
    renderTelegramDetectBox(ui, "checking", {});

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
        const foundId = String(res.chat_id);
        tgDetectedMeta = { chatId: foundId, chatLabel: res.chat_label || "" };
        onboardTgChat.value = foundId;
        tgChatInput.value = foundId;
        tgManualOpen[context] = false;
        stopTelegramDetect(true);
        return;
      }

      if (res.status === "waiting_for_message") {
        tgDetectPhase = "waiting";
        tgDetectWaitingOpts = {
          botUsername: res.bot_username || "",
          message: res.message || "",
        };
        syncTelegramUI(context);
        renderTelegramDetectBox(ui, "waiting", tgDetectWaitingOpts);
        if (Date.now() >= deadline) {
          stopTelegramDetect(false);
          renderTelegramDetectBox(ui, "warn", {
            message: t("tg.detect_timeout_msg"),
          });
          return;
        }
        tgDetectTimer = setTimeout(pollOnce, TG_DETECT_POLL_MS);
        return;
      }

      stopTelegramDetect(false);
      const kind =
        res.status === "missing_token" || res.status === "webhook_conflict" ? "warn" : "error";
      renderTelegramDetectBox(ui, kind, {
        message: localizedTelegramError(res.error_code || res.status, res.message),
      });
    }

    await pollOnce();
  }

  async function runTelegramTest(context) {
    const ui = getTelegramUI(context);
    tgTestInFlight[context] = true;
    ui.feedbackEl.textContent = "";
    ui.feedbackEl.className = "feedback-text";
    syncTelegramUI(context);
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
      ui.feedbackEl.textContent = t("tg.test_delivered");
      ui.feedbackEl.className = "feedback-text feedback-ok";
    } catch (err) {
      ui.feedbackEl.textContent = err.message;
      ui.feedbackEl.className = "feedback-text feedback-err";
    } finally {
      tgTestInFlight[context] = false;
      syncTelegramUI(context);
    }
  }

  function bindTelegramContextListeners(context) {
    const ui = getTelegramUI(context);
    ui.tokenInput.addEventListener("input", function () {
      if (tgDetectActiveContext === context) {
        stopTelegramDetect(true);
      } else {
        clearTelegramDetectBox(ui.detectBox);
      }
      ui.feedbackEl.textContent = "";
      ui.feedbackEl.className = "feedback-text";
      syncTelegramUI(context);
    });

    ui.chatInput.addEventListener("input", function () {
      const val = ui.chatInput.value.trim();
      if (tgDetectedMeta.chatId && tgDetectedMeta.chatId !== val) {
        tgDetectedMeta = { chatId: "", chatLabel: "" };
      }
      ui.feedbackEl.textContent = "";
      ui.feedbackEl.className = "feedback-text";
      syncTelegramUI(context);
    });

    ui.manualToggleBtn.addEventListener("click", function () {
      tgManualOpen[context] = !tgManualOpen[context];
      syncTelegramUI(context);
      if (tgManualOpen[context]) {
        ui.chatInput.focus();
      }
    });
  }

  // ================================================================
  // Event Listeners
  // ================================================================

  if (onboardLangSelect) {
    onboardLangSelect.addEventListener("change", function () {
      loadLanguage(onboardLangSelect.value, true);
    });
  }

  if (settingsLangSelect) {
    settingsLangSelect.addEventListener("change", function () {
      loadLanguage(settingsLangSelect.value, true);
    });
  }

  if (onboardCameraSelect) {
    onboardCameraSelect.addEventListener("change", function () {
      handleCameraSwitch(onboardCameraSelect, "onboarding");
    });
  }

  if (settingsCameraSelect) {
    settingsCameraSelect.addEventListener("change", function () {
      handleCameraSwitch(settingsCameraSelect, "settings");
    });
  }

  if (refreshCamerasBtn) {
    refreshCamerasBtn.addEventListener("click", function () {
      fetchCameras(true, true);
    });
  }

  onboardStartScanBtn.addEventListener("click", function () {
    runGuidedScan("onboarding");
  });

  bindTelegramContextListeners("onboarding");
  bindTelegramContextListeners("settings");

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
        const cfg = await apiRequest("POST", "/api/settings", payload);
        applyConfigToForm(cfg);
      }
      inOnboardingStep2 = false;
      await pollStatus();
      setActiveTab("guard");
      showToast(t("onboarding.ready_toast"), false);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      syncTelegramUI("onboarding");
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
      const isActive = Boolean(
        currentStatus && (currentStatus.armed || currentStatus.state === "camera_error")
      );
      if (isActive) {
        const st = await apiRequest("POST", "/api/disarm", {});
        renderStatus(st);
        showToast(t("monitor.stopped_toast"), false);
      } else {
        const st = await apiRequest("POST", "/api/arm", {});
        renderStatus(st);
        showToast(t("monitor.started_toast"), false);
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
    togglePreviewBtn.textContent = previewVisible
      ? t("monitor.hide_preview")
      : t("monitor.show_preview");
    if (currentStatus) {
      renderStatus(currentStatus);
    }
    pollPreview();
  });

  async function selectModeCard(card) {
    const mode = card.getAttribute("data-mode");
    const payload = { mode: mode };
    if (mode === "walk_away") {
      payload.walk_away_seconds = Number(walkAwayInput.value) || 30;
    }
    try {
      const cfg = await apiRequest("POST", "/api/settings", payload);
      applyConfigToForm(cfg);
      await pollStatus();
      showToast(t("mode.switched_toast", { mode: modeLabel(mode) }), false);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  modeCards.forEach(function (card) {
    card.addEventListener("click", function (ev) {
      if (ev.target === walkAwayInput) {
        return;
      }
      selectModeCard(card);
    });
    if (card.tagName !== "BUTTON") {
      card.addEventListener("keydown", function (ev) {
        if (
          ev.target === walkAwayInput ||
          (ev.target && ev.target.closest && ev.target.closest("#walk-away-input"))
        ) {
          return;
        }
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectModeCard(card);
        }
      });
    }
  });

  walkAwayInput.addEventListener("change", async function () {
    try {
      const cfg = await apiRequest("POST", "/api/settings", {
        walk_away_seconds: Number(walkAwayInput.value),
      });
      applyConfigToForm(cfg);
      showToast(t("mode.walk_away_updated_toast"), false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  toleranceSlider.addEventListener("input", updateToleranceBadge);

  saveSettingsBtn.addEventListener("click", async function () {
    saveSettingsBtn.disabled = true;
    try {
      const cfg = await apiRequest("POST", "/api/settings", {
        tolerance: Number(toleranceSlider.value),
        streak_limit: Number(streakInput.value),
        shoulder_surf_streak: Number(surfStreakInput.value),
        owner_grace: Number(graceInput.value),
        lock_cooldown: Number(cooldownInput.value),
        walk_away_seconds: Number(walkAwayInput.value),
      });
      applyConfigToForm(cfg);
      await pollStatus();
      showToast(t("settings.saved_toast"), false);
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
      const cfg = await apiRequest("POST", "/api/settings", payload);
      tgManualOpen.settings = false;
      applyConfigToForm(cfg);
      await pollStatus();
      showToast(t("tg.saved_toast"), false);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      saveTgBtn.disabled = false;
      syncTelegramUI("settings");
    }
  });

  clearTgBtn.addEventListener("click", async function () {
    if (!window.confirm(t("tg.clear_confirm"))) {
      return;
    }
    stopTelegramDetect(true);
    tgTestFeedback.textContent = "";
    tgTestFeedback.className = "feedback-text";
    try {
      const cfg = await apiRequest("POST", "/api/settings", { clear_tg_token: true });
      applyConfigToForm(cfg);
      await pollStatus();
      showToast(t("tg.cleared_toast"), false);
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
    if (!window.confirm(t("profile.reset_confirm"))) {
      return;
    }
    scanSessionId += 1;
    scanAbort = true;
    scanRunning = false;
    captureInFlight = false;
    stopTelegramDetect(true);
    try {
      await apiRequest("DELETE", "/api/enrollment");
      activeTopLevelView = null;
      onboardingCameraStarted = false;
      onboardingCameraFailed = false;
      inOnboardingStep2 = false;
      await pollStatus();
      showToast(t("profile.deleted_toast"), false);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  refreshSnapsBtn.addEventListener("click", function () {
    refreshSnapshots({ showErrors: true });
  });

  if (snapsSelectAllBtn) {
    snapsSelectAllBtn.addEventListener("click", function () {
      if (selectedSnapshots.size === snapshotsList.length && snapshotsList.length > 0) {
        selectedSnapshots.clear();
      } else {
        snapshotsList.forEach(function (item) {
          selectedSnapshots.add(item.filename);
        });
      }
      renderSnapshotsGrid();
    });
  }

  if (snapsDeleteSelectedBtn) {
    snapsDeleteSelectedBtn.addEventListener("click", deleteSelectedSnapshots);
  }

  if (snapsCancelSelectBtn) {
    snapsCancelSelectBtn.addEventListener("click", function () {
      selectedSnapshots.clear();
      renderSnapshotsGrid();
    });
  }

  if (lightboxPrevBtn) {
    lightboxPrevBtn.addEventListener("click", function () {
      stepLightbox(-1);
    });
  }

  if (lightboxNextBtn) {
    lightboxNextBtn.addEventListener("click", function () {
      stepLightbox(1);
    });
  }

  if (lightboxDeleteBtn) {
    lightboxDeleteBtn.addEventListener("click", function () {
      if (lightboxOpen && lightboxFilename) {
        deleteSingleSnapshot(lightboxFilename, lightboxDeleteBtn);
      }
    });
  }

  if (lightboxCloseBtn) {
    lightboxCloseBtn.addEventListener("click", closeLightbox);
  }

  if (snapshotLightbox) {
    snapshotLightbox.addEventListener("click", function (ev) {
      if (ev.target === snapshotLightbox) {
        closeLightbox();
      }
    });
  }

  document.addEventListener("keydown", function (ev) {
    if (!lightboxOpen) {
      return;
    }
    if (ev.key === "Escape") {
      ev.preventDefault();
      closeLightbox();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      stepLightbox(-1);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      stepLightbox(1);
    } else if (ev.key === "Delete") {
      ev.preventDefault();
      if (lightboxFilename && !lightboxDeleteInFlight) {
        deleteSingleSnapshot(lightboxFilename, lightboxDeleteBtn);
      }
    }
  });

  clearSnapsBtn.addEventListener("click", async function () {
    if (!window.confirm(t("snapshots.clear_confirm"))) {
      return;
    }
    try {
      const res = await apiRequest("DELETE", "/api/snapshots");
      selectedSnapshots.clear();
      if (lightboxOpen) {
        closeLightbox();
      }
      await refreshSnapshots({ showErrors: true, forceRender: true });
      showToast(t("snapshots.cleared_toast", { count: res.deleted || 0 }), false);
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

  function scheduleSnapshotsPoll() {
    if (snapshotsPollTimer) {
      clearTimeout(snapshotsPollTimer);
    }
    snapshotsPollTimer = setTimeout(async function () {
      snapshotsPollTimer = null;
      if (!document.hidden) {
        await refreshSnapshots({ background: true, showErrors: false });
      }
      scheduleSnapshotsPoll();
    }, 15000);
  }

  document.addEventListener("visibilitychange", function () {
    if (!document.hidden) {
      refreshSnapshots({ background: true, showErrors: false });
    }
  });

  // Initial load & self-scheduling polling loops
  async function init() {
    let initialLang = normalizeBrowserLang(navigator.language || "en");
    try {
      const cfg = await apiRequest("GET", "/api/config");
      applyConfigToForm(cfg);
      if (cfg.language && cfg.language !== "auto") {
        initialLang = cfg.language;
      }
    } catch (err) {
      showToast(t("settings.config_load_error", { error: err.message }), true);
    }

    await loadLanguage(initialLang, false);
    await pollStatus();
    await refreshSnapshots({ showErrors: false });
    await pollPreview();

    scheduleStatusPoll();
    schedulePreviewPoll();
    scheduleSnapshotsPoll();
  }

  init();
})();
