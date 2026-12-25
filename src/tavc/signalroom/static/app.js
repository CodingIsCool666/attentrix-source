import { demoPeople, summarizeDemoSamples } from "/static/demo.js";
import {
  aggregatePeople,
  buildLandingPreview,
  drawGallery,
  drawReportChart,
  reportChartSeekTime,
  replayAnalysisTime,
  renderParticipantList,
  renderReplayOverlay,
  renderReplayTimeline,
} from "/static/rendering.js";
import { SemanticTransportClient } from "/static/semantic-transport.js";

const AUTO_ANALYSIS_INTERVAL_SECONDS = 1.0;
const DEMO_PARTICIPANT_COUNT = 12;
const RESPONSIBLE_USE_KEY = "attentrix.responsible-use.v1";
const ACTIVE_RECORDING_ANALYSIS_KEY = "attentrix.recording-analysis.v1";
const LEGACY_RESPONSIBLE_USE_KEY = "signalroom.responsible-use.v1";
const LEGACY_ACTIVE_RECORDING_ANALYSIS_KEY =
  "signalroom.recording-analysis.v1";
const SUPPORTED_RECORDING_TYPES = Object.freeze({
  "video/mp4": "mp4",
  "video/webm": "webm",
});

const state = {
  screen: "landing",
  setupStep: 1,
  stream: null,
  crop: { x: 0, y: 0, width: 1, height: 1 },
  cropDrag: null,
  sessionId: "",
  demo: false,
  paused: false,
  startedAt: 0,
  latestPeople: [],
  latestRoom: null,
  lastSampleAt: 0,
  timeline: [],
  analysisInFlight: false,
  analysisIdlePromise: null,
  analysisIntervalMs: AUTO_ANALYSIS_INTERVAL_SECONDS * 1000,
  analysisTimer: 0,
  clockTimer: 0,
  demoTimer: 0,
  renderFrame: 0,
  demoTick: 0,
  recordingEnabled: false,
  mediaRecorder: null,
  recordingChunks: [],
  recordingStopPromise: null,
  recordingStartedAt: 0,
  recordingAudioCaptured: false,
  recordingSharedAudioCaptured: false,
  recordingMicrophoneCaptured: false,
  recordingAudioContext: null,
  recordingAudioNodes: [],
  recordingMixedAudioTrack: null,
  presenterMicrophoneStream: null,
  captureAudioAvailable: false,
  reportChartPointerId: null,
  semanticClient: null,
  semanticSnapshot: null,
  productMode: "production",
  productVersion: "",
  productFeatures: {
    local_inference: true,
    audio_capture: false,
    replay_audio_capture: false,
    microphone_capture: false,
    audio_analysis: false,
    review_recording: false,
    recording_analysis: false,
    session_replay: false,
    research_controls: false,
    eye_gaze: false,
  },
  maxRecordingBytes: 512 * 1024 * 1024,
  uploadFile: null,
  uploadObjectUrl: "",
  uploadDuration: 0,
  uploadCrop: { x: 0, y: 0, width: 1, height: 1 },
  uploadCropDrag: null,
  recordingAnalysisSessionId: "",
  recordingAnalysisStatus: null,
  recordingAnalysisPollTimer: 0,
  recordingAnalysisPreviewRevision: 0,
  recordingAnalysisAutoOpen: false,
  replayPayload: null,
  replayCursor: null,
  reportTimeline: [],
  pendingStart: null,
};

const byId = (id) => document.getElementById(id);
const percentage = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 0 });

initialize().catch((error) => showToast(readableError(error), "error"));

async function initialize() {
  buildLandingPreview(byId("landingPreviewGrid"));
  initLandingMotion();
  bindNavigation();
  bindSetup();
  bindRecordingAnalysis();
  bindLiveControls();
  bindCropTool();
  bindUploadCropTool();
  bindBackgroundAnalysis();
  bindReplay();
  bindPrivacyDialog();
  await configureProduct();
  configureRecordingOption();
  window.addEventListener("resize", drawCurrentGallery, { passive: true });
  window.addEventListener("resize", redrawReportChart, { passive: true });
  window.addEventListener("pagehide", stopMedia);
  window.addEventListener("beforeunload", (event) => {
    if (state.screen !== "live") return;
    event.preventDefault();
    event.returnValue = "";
  });
  showScreen("landing");
  await restoreBackgroundAnalysis();
}

function initLandingMotion() {
  const landing = document.querySelector(".landing-screen");
  const progress = byId("scrollProgressBar");
  const revealTargets = [...document.querySelectorAll("[data-reveal]")];
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const updateProgress = () => {
    if (!landing || !progress) return;
    const available = Math.max(landing.scrollHeight - window.innerHeight, 1);
    const amount = Math.min(Math.max(window.scrollY / available, 0), 1);
    progress.style.transform = `scaleX(${amount})`;
  };
  window.addEventListener("scroll", updateProgress, { passive: true });
  window.addEventListener("resize", updateProgress, { passive: true });
  updateProgress();

  if (reducedMotion || !("IntersectionObserver" in window)) {
    revealTargets.forEach((target) => target.classList.add("is-visible"));
    return;
  }

  document.documentElement.classList.add("motion-ready");
  revealTargets.forEach((target, index) => {
    target.classList.add("reveal-on-scroll");
    target.style.setProperty("--reveal-delay", `${(index % 3) * 45}ms`);
  });
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add("is-visible");
      observer.unobserve(entry.target);
    });
  }, { rootMargin: "0px 0px -8%", threshold: 0.12 });
  revealTargets.forEach((target) => observer.observe(target));
}

function bindNavigation() {
  ["startSessionButton", "headerStartButton", "footerStartButton"].forEach((id) => {
    byId(id).addEventListener("click", () => requestOpenSetup(false));
  });
  byId("analyzeRecordingButton").addEventListener("click", requestOpenRecording);
  byId("landingDemoButton").addEventListener("click", () => openSetup(true));
  ["setupHomeButton", "recordingHomeButton", "reportHomeButton"].forEach((id) => {
    byId(id).addEventListener("click", returnHome);
  });
  byId("liveHomeButton").addEventListener("click", returnHomeFromLive);
  byId("setupExitButton").addEventListener("click", returnHome);
  byId("recordingExitButton").addEventListener("click", returnHome);
  byId("newSessionButton").addEventListener("click", () => requestOpenSetup(false));
}

function bindSetup() {
  byId("tryDemoButton").addEventListener("click", revealDemo);
  byId("startDemoButton").addEventListener("click", startDemoSession);
  byId("chooseZoomButton").addEventListener("click", chooseZoomWindow);
  byId("useFullWindowButton").addEventListener("click", useFullWindow);
  byId("startLiveButton").addEventListener("click", startCapturedSession);
  byId("retainReviewVideo").addEventListener("change", updateRecordingChoice);
  byId("retainPresenterMicrophone").addEventListener("change", updateRecordingChoice);
  document.querySelectorAll("[data-back-step]").forEach((button) => {
    button.addEventListener("click", () => setSetupStep(Number(button.dataset.backStep)));
  });
}

function bindRecordingAnalysis() {
  const input = byId("recordingFileInput");
  const dropzone = byId("recordingDropZone");
  input.addEventListener("change", () => {
    selectRecordingFile(input.files?.[0]).catch((error) => {
      showToast(readableError(error), "error");
    });
  });
  ["dragenter", "dragover"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragging");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragging");
    });
  });
  dropzone.addEventListener("drop", (event) => {
    selectRecordingFile(event.dataTransfer?.files?.[0]).catch((error) => {
      showToast(readableError(error), "error");
    });
  });
  byId("replaceRecordingButton").addEventListener("click", () => input.click());
  byId("backToRecordingFileButton").addEventListener("click", () => setRecordingStep(1));
  byId("useFullUploadButton").addEventListener("click", useFullUpload);
  byId("toggleUploadPreviewButton").addEventListener("click", toggleUploadPreview);
  byId("uploadPreviewScrubber").addEventListener("input", (event) => {
    const preview = byId("uploadPreview");
    preview.currentTime = clamp(Number(event.target.value), 0, state.uploadDuration);
  });
  const preview = byId("uploadPreview");
  preview.addEventListener("timeupdate", updateUploadPreviewTime);
  preview.addEventListener("play", () => setButtonLabel(byId("toggleUploadPreviewButton"), "Pause preview"));
  preview.addEventListener("pause", () => setButtonLabel(byId("toggleUploadPreviewButton"), "Play preview"));
  byId("startRecordingAnalysisButton").addEventListener("click", analyzeUploadedRecording);
}

function bindBackgroundAnalysis() {
  byId("backgroundAnalysisOpenButton").addEventListener("click", () => {
    openTrackedRecordingAnalysis().catch((error) => {
      showToast(readableError(error), "error");
    });
  });
  byId("backgroundAnalysisDismissButton").addEventListener("click", () => {
    clearTrackedRecordingAnalysis();
  });
}

function bindUploadCropTool() {
  const workspace = byId("uploadCropWorkspace");
  workspace.addEventListener("pointerdown", (event) => {
    if (!state.uploadFile) return;
    byId("uploadPreview").pause();
    const point = workspacePoint(event, workspace);
    state.uploadCropDrag = { start: point, current: point };
    workspace.setPointerCapture(event.pointerId);
    updateUploadCropFromDrag();
  });
  workspace.addEventListener("pointermove", (event) => {
    if (!state.uploadCropDrag) return;
    state.uploadCropDrag = {
      ...state.uploadCropDrag,
      current: workspacePoint(event, workspace),
    };
    updateUploadCropFromDrag();
  });
  const finish = (event) => {
    if (!state.uploadCropDrag) return;
    state.uploadCropDrag = {
      ...state.uploadCropDrag,
      current: workspacePoint(event, workspace),
    };
    updateUploadCropFromDrag(true);
    state.uploadCropDrag = null;
  };
  workspace.addEventListener("pointerup", finish);
  workspace.addEventListener("pointercancel", () => {
    state.uploadCropDrag = null;
  });
}

function bindReplay() {
  const video = byId("reportReplayVideo");
  const chart = byId("reportChart");
  video.addEventListener("timeupdate", () => updateReplayAtTime(video.currentTime));
  video.addEventListener("seeking", () => updateReplayAtTime(video.currentTime));
  video.addEventListener("seeked", () => updateReplayAtTime(video.currentTime));
  video.addEventListener("loadedmetadata", () => {
    configureReplayMedia(video).catch((error) => {
      showToast(`The replay timeline could not open: ${readableError(error)}`, "error");
    });
  });
  chart.addEventListener("pointerdown", (event) => {
    if (!state.replayPayload || (event.button !== 0 && event.pointerType !== "touch")) return;
    event.preventDefault();
    state.reportChartPointerId = event.pointerId;
    chart.setPointerCapture?.(event.pointerId);
    seekReportChartAtClientX(event.clientX);
  });
  chart.addEventListener("pointermove", (event) => {
    if (state.reportChartPointerId !== event.pointerId) return;
    event.preventDefault();
    seekReportChartAtClientX(event.clientX);
  });
  const finishChartDrag = (event) => {
    if (state.reportChartPointerId !== event.pointerId) return;
    seekReportChartAtClientX(event.clientX);
    chart.releasePointerCapture?.(event.pointerId);
    state.reportChartPointerId = null;
  };
  chart.addEventListener("pointerup", finishChartDrag);
  chart.addEventListener("pointercancel", (event) => {
    if (state.reportChartPointerId === event.pointerId) state.reportChartPointerId = null;
  });
  chart.addEventListener("keydown", (event) => {
    if (!state.replayPayload) return;
    const current = replayAnalysisTime(video.currentTime, replayTimelineOffset());
    const finalSample = state.reportTimeline[state.reportTimeline.length - 1];
    const lastTime = Number(finalSample?.captured_at || 0);
    const target = event.key === "ArrowLeft" ? current - 5
      : event.key === "ArrowRight" ? current + 5
      : event.key === "Home" ? 0
      : event.key === "End" ? lastTime
      : null;
    if (target == null) return;
    event.preventDefault();
    seekReportReplay(target);
  });
}

function replayTimelineOffset() {
  return Number(state.replayPayload?.recording?.timeline_offset_seconds || 0);
}

function seekReportChartAtClientX(clientX) {
  const chart = byId("reportChart");
  const bounds = chart.getBoundingClientRect();
  const signalTime = reportChartSeekTime(
    Number(clientX) - bounds.left,
    bounds.width,
    state.reportTimeline,
  );
  if (signalTime != null) seekReportReplay(signalTime);
}

function seekReportReplay(signalTime) {
  const video = byId("reportReplayVideo");
  const measuredDuration = Number(video.duration);
  const duration = Number.isFinite(measuredDuration) && measuredDuration > 0
    ? measuredDuration
    : Number(state.replayPayload?.recording?.duration_seconds || 0);
  const videoTime = clamp(Number(signalTime || 0) + replayTimelineOffset(), 0, duration);
  video.currentTime = videoTime;
  updateReplayAtTime(videoTime);
}

function setReportChartInteractive(enabled) {
  const chart = byId("reportChart");
  chart.classList.toggle("is-seekable", Boolean(enabled));
  state.reportChartPointerId = null;
  if (enabled) {
    chart.tabIndex = 0;
    chart.setAttribute("role", "slider");
    chart.setAttribute("aria-label", "Audience state timeline. Drag or use arrow keys to seek the local replay.");
    chart.setAttribute("aria-valuemin", "0");
    const finalSample = state.reportTimeline[state.reportTimeline.length - 1];
    chart.setAttribute("aria-valuemax", String(Math.max(Number(finalSample?.captured_at || 0), 0)));
    return;
  }
  chart.removeAttribute("tabindex");
  chart.setAttribute("role", "img");
  chart.setAttribute("aria-label", "One hundred percent stacked timeline showing the share of measurable participants who were engaged, confused, or drifting");
  chart.removeAttribute("aria-valuemin");
  chart.removeAttribute("aria-valuemax");
  chart.removeAttribute("aria-valuenow");
}

async function configureReplayMedia(video) {
  await resolveVideoDuration(video);
  const frame = byId("reportReplayFrame");
  if (video.videoWidth && video.videoHeight) {
    frame.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  }
  prepareReplayTimeline();
  updateReplayAtTime(video.currentTime);
}

function configureRecordingOption() {
  const toggle = byId("retainReviewVideo");
  const microphoneToggle = byId("retainPresenterMicrophone");
  const recordingRow = toggle.closest(".recording-option");
  const microphoneRow = microphoneToggle.closest(".recording-option");
  const supported = state.productFeatures.review_recording
    && typeof window.MediaRecorder === "function";
  const microphoneSupported = supported
    && state.productFeatures.microphone_capture
    && typeof navigator.mediaDevices?.getUserMedia === "function";
  if (recordingRow) recordingRow.hidden = !state.productFeatures.review_recording;
  if (microphoneRow) microphoneRow.hidden = !state.productFeatures.microphone_capture;
  toggle.disabled = !supported;
  if (!supported) toggle.checked = false;
  microphoneToggle.disabled = !microphoneSupported || !toggle.checked;
  if (microphoneToggle.disabled) microphoneToggle.checked = false;
  updateRecordingChoice();
}

function updateRecordingChoice() {
  const toggle = byId("retainReviewVideo");
  const microphoneToggle = byId("retainPresenterMicrophone");
  const note = byId("setupPrivacyNote");
  const microphoneSupported = state.productFeatures.microphone_capture
    && typeof navigator.mediaDevices?.getUserMedia === "function";
  microphoneToggle.disabled = toggle.disabled || !toggle.checked || !microphoneSupported;
  if (microphoneToggle.disabled) microphoneToggle.checked = false;
  if (!state.productFeatures.review_recording) {
    note.textContent = "No meeting video will be saved";
  } else if (toggle.disabled) {
    note.textContent = "Local replay is unavailable in this browser";
  } else if (toggle.checked) {
    const microphoneRequested = microphoneToggle.checked;
    if (state.captureAudioAvailable && microphoneRequested) {
      note.textContent = "Video, shared audio, and presenter microphone will be stored locally";
    } else if (microphoneRequested) {
      note.textContent = "Video and presenter microphone will be stored locally";
    } else if (state.captureAudioAvailable) {
      note.textContent = "Video and shared audio will be stored locally on this computer";
    } else {
      note.textContent = "Video will be stored locally; select presenter microphone to include your voice";
    }
  } else {
    note.textContent = "No video will be saved";
  }
}

async function configureProduct() {
  const health = await api("/health");
  state.productMode = String(health.product_mode || "production");
  state.productVersion = String(health.product_version || "");
  state.productFeatures = {
    ...state.productFeatures,
    ...(health.features || {}),
  };
  state.maxRecordingBytes = Math.max(
    Number(health.limits?.recording_upload_bytes || state.maxRecordingBytes),
    1,
  );
  document.documentElement.dataset.productMode = state.productMode;
  byId("productVersion").textContent = state.productVersion
    ? `v${state.productVersion}`
    : "";
  if (state.productMode === "production") {
    byId("landingPrivacyNote").textContent =
      "Runs locally. Video and selected replay audio are saved only when you turn on local replay.";
    byId("videoPrivacyTitle").textContent = "You choose what is saved";
    byId("videoPrivacyCopy").textContent =
      "Local replay is optional and off by default. Saved video and selected audio stay on this computer, and audio is never analyzed.";
  }
  byId("recordingLimitCopy").textContent =
    `Stored locally \u00b7 up to ${formatFileSize(state.maxRecordingBytes)}`;
}

function bindPrivacyDialog() {
  const dialog = byId("privacyDialog");
  const agreement = byId("responsibleUseAgreement");
  const accept = byId("acceptPrivacyButton");
  agreement.addEventListener("change", () => {
    accept.disabled = !agreement.checked;
  });
  accept.addEventListener("click", () => {
    try {
      window.localStorage.setItem(RESPONSIBLE_USE_KEY, "accepted");
    } catch (_) {
      // The agreement still applies for the current session.
    }
    dialog.close("confirm");
    const pending = state.pendingStart;
    state.pendingStart = null;
    if (pending?.destination === "recording") openRecordingAnalysis();
    else if (pending) openSetup(Boolean(pending.showDemo));
  });
  dialog.addEventListener("close", () => {
    if (dialog.returnValue !== "confirm") state.pendingStart = null;
    agreement.checked = false;
    accept.disabled = true;
  });
}

function requestOpenSetup(showDemo) {
  if (backgroundAnalysisActive()) {
    showToast(
      "The recording is still being analyzed. Start a live session after it finishes.",
      "info",
    );
    return;
  }
  if (showDemo || state.productMode !== "production" || responsibleUseAccepted()) {
    openSetup(showDemo);
    return;
  }
  state.pendingStart = { destination: "setup", showDemo };
  byId("privacyDialog").showModal();
  byId("responsibleUseAgreement").focus();
}

function requestOpenRecording() {
  if (!state.productFeatures.recording_analysis) {
    showToast("Recording analysis is unavailable in this release.", "error");
    return;
  }
  if (state.productMode !== "production" || responsibleUseAccepted()) {
    openRecordingAnalysis();
    return;
  }
  state.pendingStart = { destination: "recording" };
  byId("privacyDialog").showModal();
}

function responsibleUseAccepted() {
  try {
    return (
      window.localStorage.getItem(RESPONSIBLE_USE_KEY) === "accepted" ||
      window.localStorage.getItem(LEGACY_RESPONSIBLE_USE_KEY) === "accepted"
    );
  } catch (_) {
    return false;
  }
}

function bindLiveControls() {
  byId("pauseSessionButton").addEventListener("click", togglePause);
  byId("endSessionButton").addEventListener("click", () => byId("endSessionDialog").showModal());
  byId("confirmEndSessionButton").addEventListener("click", () => {
    byId("endSessionDialog").close();
    endSession();
  });
}

function bindCropTool() {
  const workspace = byId("cropWorkspace");
  workspace.addEventListener("pointerdown", (event) => {
    if (!state.stream) return;
    const point = workspacePoint(event, workspace);
    state.cropDrag = { start: point, current: point };
    workspace.setPointerCapture(event.pointerId);
    updateCropFromDrag();
  });
  workspace.addEventListener("pointermove", (event) => {
    if (!state.cropDrag) return;
    state.cropDrag = { ...state.cropDrag, current: workspacePoint(event, workspace) };
    updateCropFromDrag();
  });
  const finish = (event) => {
    if (!state.cropDrag) return;
    state.cropDrag = { ...state.cropDrag, current: workspacePoint(event, workspace) };
    updateCropFromDrag(true);
    state.cropDrag = null;
  };
  workspace.addEventListener("pointerup", finish);
  workspace.addEventListener("pointercancel", () => { state.cropDrag = null; });
}

function openSetup(showDemo) {
  resetSessionState();
  showScreen("setup");
  setSetupStep(1);
  if (showDemo) revealDemo();
}

function openRecordingAnalysis() {
  resetSessionState();
  showScreen("recording");
  if (backgroundAnalysisActive()) {
    state.recordingAnalysisAutoOpen = true;
    setRecordingStep(3);
    renderRecordingAnalysisStatus(state.recordingAnalysisStatus);
  } else {
    setRecordingStep(1);
  }
}

function returnHome() {
  resetSessionState();
  showScreen("landing");
}

async function returnHomeFromLive() {
  const sessionId = state.sessionId;
  const isDemo = state.demo;
  clearLiveTimers();
  stopSemanticTransport();
  stopMedia();
  if (sessionId && !isDemo) {
    try {
      await waitForLiveAnalysisIdle();
      await api(`/api/sessions/${encodeURIComponent(sessionId)}/finish`, {
        method: "POST",
        timeoutMs: 30000,
      });
    } catch (error) {
      console.warn("ATTENTRIX could not finalize the abandoned live session.", error);
    }
  }
  returnHome();
}

function showScreen(name) {
  state.screen = name;
  document.querySelectorAll("[data-screen]").forEach((screen) => {
    screen.classList.toggle("is-active", screen.dataset.screen === name);
  });
  window.history.replaceState(null, "", name === "landing" ? "#home" : `#${name}`);
  window.scrollTo({ top: 0, behavior: "auto" });
  const heading = document.querySelector(`[data-screen="${name}"] h1`);
  if (heading) {
    heading.setAttribute("tabindex", "-1");
    heading.focus({ preventScroll: true });
  }
}

function setSetupStep(step) {
  state.setupStep = Math.max(1, Math.min(step, 2));
  document.querySelectorAll("[data-setup-panel]").forEach((panel) => {
    panel.classList.toggle("is-active", Number(panel.dataset.setupPanel) === state.setupStep);
  });
  document.querySelectorAll("[data-setup-step]").forEach((item) => {
    const itemStep = Number(item.dataset.setupStep);
    item.classList.toggle("is-current", itemStep === state.setupStep);
    item.classList.toggle("is-complete", itemStep < state.setupStep);
  });
}

function setRecordingStep(step) {
  const next = Math.max(1, Math.min(Number(step) || 1, 3));
  document.querySelectorAll("[data-recording-panel]").forEach((panel) => {
    panel.classList.toggle("is-active", Number(panel.dataset.recordingPanel) === next);
  });
  document.querySelectorAll("[data-recording-step]").forEach((item) => {
    const itemStep = Number(item.dataset.recordingStep);
    item.classList.toggle("is-current", itemStep === next);
    item.classList.toggle("is-complete", itemStep < next);
  });
  const heading = document.querySelector(`[data-recording-panel="${next}"] h1`);
  if (heading) {
    heading.setAttribute("tabindex", "-1");
    heading.focus({ preventScroll: true });
  }
}

async function selectRecordingFile(file) {
  if (!file) return;
  const contentType = recordingContentType(file);
  if (!contentType) {
    throw new Error("Choose an MP4 or WebM meeting recording.");
  }
  if (file.size <= 0) throw new Error("The selected recording is empty.");
  if (file.size > state.maxRecordingBytes) {
    throw new Error(
      `The selected recording is larger than ${formatFileSize(state.maxRecordingBytes)}.`,
    );
  }
  releaseUploadPreview();
  state.uploadFile = file;
  state.uploadObjectUrl = URL.createObjectURL(file);
  const preview = byId("uploadPreview");
  preview.src = state.uploadObjectUrl;
  preview.load();
  await waitForVideoMetadata(preview);
  const duration = await resolveVideoDuration(preview);
  if (!Number.isFinite(duration) || duration <= 0) {
    releaseUploadPreview();
    throw new Error("ATTENTRIX could not read the recording duration.");
  }
  state.uploadDuration = duration;
  useFullUpload();
  const openingMoment = Math.min(Math.max(duration * 0.08, 0.1), 4);
  await seekVideo(preview, openingMoment);
  byId("recordingFileName").textContent = file.name;
  byId("recordingFileDetails").textContent = [
    formatDuration(duration),
    formatFileSize(file.size),
    contentType === "video/mp4" ? "MP4" : "WebM",
  ].join(" \u00b7 ");
  byId("recordingFileSummary").hidden = false;
  const scrubber = byId("uploadPreviewScrubber");
  scrubber.max = String(duration);
  scrubber.value = String(preview.currentTime);
  updateUploadPreviewTime();
  setRecordingStep(2);
}

function recordingContentType(file) {
  const declared = String(file?.type || "").split(";", 1)[0].trim().toLowerCase();
  if (SUPPORTED_RECORDING_TYPES[declared]) return declared;
  const extension = String(file?.name || "").split(".").pop()?.toLowerCase();
  if (extension === "mp4") return "video/mp4";
  if (extension === "webm") return "video/webm";
  return "";
}

function useFullUpload() {
  state.uploadCrop = { x: 0, y: 0, width: 1, height: 1 };
  renderUploadCropSelection();
}

function updateUploadCropFromDrag(commit = false) {
  if (!state.uploadCropDrag) return;
  const { start, current } = state.uploadCropDrag;
  const selection = {
    x: Math.min(start.x, current.x),
    y: Math.min(start.y, current.y),
    width: Math.abs(current.x - start.x),
    height: Math.abs(current.y - start.y),
  };
  if (commit && (selection.width < 0.08 || selection.height < 0.08)) {
    showToast("Select a larger participant area.", "error");
    return;
  }
  state.uploadCrop = selection;
  renderUploadCropSelection();
}

function renderUploadCropSelection() {
  const selection = byId("uploadCropSelection");
  selection.style.left = `${state.uploadCrop.x * 100}%`;
  selection.style.top = `${state.uploadCrop.y * 100}%`;
  selection.style.width = `${state.uploadCrop.width * 100}%`;
  selection.style.height = `${state.uploadCrop.height * 100}%`;
  const full = state.uploadCrop.x === 0
    && state.uploadCrop.y === 0
    && state.uploadCrop.width === 1
    && state.uploadCrop.height === 1;
  byId("uploadCropDimensions").textContent = full
    ? "Full recording selected"
    : `${Math.round(state.uploadCrop.width * 100)}% x ${Math.round(state.uploadCrop.height * 100)}% of the recording`;
  byId("uploadCropInstruction").hidden = !full;
}

async function toggleUploadPreview() {
  const preview = byId("uploadPreview");
  if (!state.uploadFile) return;
  if (preview.paused) {
    try {
      await preview.play();
    } catch (error) {
      showToast(readableError(error), "error");
    }
  } else {
    preview.pause();
  }
}

function updateUploadPreviewTime() {
  const preview = byId("uploadPreview");
  const current = Math.max(Number(preview.currentTime) || 0, 0);
  const duration = Math.max(Number(preview.duration) || state.uploadDuration || 0, 0);
  byId("uploadPreviewScrubber").value = String(current);
  byId("uploadPreviewTime").textContent =
    `${formatDuration(current)} / ${formatDuration(duration)}`;
}

function revealDemo() {
  byId("demoCallout").hidden = false;
}

async function chooseZoomWindow() {
  if (!navigator.mediaDevices?.getDisplayMedia) {
    showToast("Window capture is not available in this browser.", "error");
    return;
  }
  const button = byId("chooseZoomButton");
  button.disabled = true;
  byId("captureStatus").textContent = "Opening the window picker...";
  stopMedia();
  try {
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { ideal: 10, max: 15 }, cursor: "never" },
      audio: Boolean(state.productFeatures.replay_audio_capture),
      systemAudio: "include",
      preferCurrentTab: false,
      selfBrowserSurface: "exclude",
      surfaceSwitching: "exclude",
    });
    state.stream = stream;
    state.captureAudioAvailable = stream.getAudioTracks().length > 0;
    const preview = byId("capturePreview");
    preview.srcObject = stream;
    byId("liveCaptureSource").srcObject = stream;
    await preview.play();
    await byId("liveCaptureSource").play();
    stream.getVideoTracks()[0]?.addEventListener("ended", handleCaptureEnded, { once: true });
    useFullWindow();
    byId("captureStatus").textContent = state.captureAudioAvailable
      ? "Zoom window connected. Shared audio is available for optional local replay."
      : "Zoom window connected. Shared audio is unavailable; you can still add presenter microphone audio below.";
    updateRecordingChoice();
    setSetupStep(2);
  } catch (error) {
    const message = error?.name === "NotAllowedError" ? "Window sharing was canceled." : readableError(error);
    byId("captureStatus").textContent = message;
    showToast(message, "error");
  } finally {
    button.disabled = false;
  }
}

function handleCaptureEnded() {
  stopPresenterMicrophone();
  state.stream = null;
  if (state.screen === "live") {
    state.paused = true;
    byId("stageMessage").textContent = "Zoom window sharing stopped. End the session or start a new one.";
    byId("stageMessage").hidden = false;
    byId("liveStatusText").textContent = "Capture stopped";
  } else {
    byId("captureStatus").textContent = "Window sharing stopped. Choose the Zoom window again.";
    setSetupStep(1);
  }
}

async function acquirePresenterMicrophone() {
  if (!state.productFeatures.microphone_capture || !navigator.mediaDevices?.getUserMedia) {
    throw new Error("Presenter microphone capture is not available in this browser.");
  }
  stopPresenterMicrophone();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: false,
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });
    if (!stream.getAudioTracks().length) {
      stream.getTracks().forEach((track) => track.stop());
      throw new Error("The selected microphone did not provide an audio track.");
    }
    state.presenterMicrophoneStream = stream;
    return stream;
  } catch (error) {
    stopPresenterMicrophone();
    if (error?.name === "NotAllowedError") {
      throw new Error(
        "Microphone access was not allowed. Allow it for presenter audio, or turn off the presenter microphone option.",
      );
    }
    throw error;
  }
}

function stopPresenterMicrophone() {
  state.presenterMicrophoneStream?.getTracks().forEach((track) => track.stop());
  state.presenterMicrophoneStream = null;
}

function useFullWindow() {
  state.crop = { x: 0, y: 0, width: 1, height: 1 };
  renderCropSelection();
}

function workspacePoint(event, workspace) {
  const bounds = workspace.getBoundingClientRect();
  return {
    x: clamp((event.clientX - bounds.left) / bounds.width, 0, 1),
    y: clamp((event.clientY - bounds.top) / bounds.height, 0, 1),
  };
}

function updateCropFromDrag(commit = false) {
  if (!state.cropDrag) return;
  const { start, current } = state.cropDrag;
  const selection = {
    x: Math.min(start.x, current.x),
    y: Math.min(start.y, current.y),
    width: Math.abs(current.x - start.x),
    height: Math.abs(current.y - start.y),
  };
  if (commit && (selection.width < 0.08 || selection.height < 0.08)) {
    showToast("Select a larger gallery area.", "error");
    return;
  }
  state.crop = selection;
  renderCropSelection();
}

function renderCropSelection() {
  const selection = byId("cropSelection");
  selection.style.left = `${state.crop.x * 100}%`;
  selection.style.top = `${state.crop.y * 100}%`;
  selection.style.width = `${state.crop.width * 100}%`;
  selection.style.height = `${state.crop.height * 100}%`;
  const full = state.crop.x === 0 && state.crop.y === 0 && state.crop.width === 1 && state.crop.height === 1;
  byId("cropDimensions").textContent = full
    ? "Full window selected"
    : `${Math.round(state.crop.width * 100)}% x ${Math.round(state.crop.height * 100)}% of the window`;
  byId("cropInstruction").hidden = !full;
}

async function startCapturedSession() {
  if (!state.stream) {
    showToast("Choose the Zoom window first.", "error");
    setSetupStep(1);
    return;
  }
  if (state.crop.width < 0.08 || state.crop.height < 0.08) {
    showToast("Frame a larger gallery area before starting.", "error");
    return;
  }
  const button = byId("startLiveButton");
  button.disabled = true;
  setButtonLabel(button, "Preparing local model...");
  try {
    const recordingRequested = Boolean(
      state.productFeatures.review_recording
      &&
      byId("retainReviewVideo").checked && !byId("retainReviewVideo").disabled
    );
    const microphoneRequested = Boolean(
      recordingRequested
      && state.productFeatures.microphone_capture
      && byId("retainPresenterMicrophone").checked
      && !byId("retainPresenterMicrophone").disabled
    );
    if (microphoneRequested) await acquirePresenterMicrophone();
    else stopPresenterMicrophone();
    const created = await api("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        participant_count_mode: "auto",
        capture_interval_seconds: AUTO_ANALYSIS_INTERVAL_SECONDS,
        source: "zoom_window",
        store_video: recordingRequested,
      }),
    });
    state.sessionId = created.session_id;
    state.analysisIntervalMs = Math.max(
      750,
      Number(created.settings?.capture_interval_seconds || 1.5) * 1000,
    );
    await api(`/api/sessions/${encodeURIComponent(state.sessionId)}/prepare`, { method: "POST" });
    startSemanticTransport();
    state.recordingEnabled = recordingRequested;
    if (recordingRequested) {
      await startLocalReplayRecording();
      if (!state.recordingAudioCaptured) {
        showToast("Local replay is recording video only. Shared audio was unavailable and presenter microphone was not selected.", "info");
      }
    }
    beginLiveSession(false);
  } catch (error) {
    discardLocalReplayRecording();
    showToast(readableError(error), "error");
  } finally {
    button.disabled = false;
    setButtonLabel(button, "Start live view");
  }
}

function setButtonLabel(button, label) {
  const text = button.querySelector(".button-label");
  if (text) text.textContent = label;
  else button.textContent = label;
}

function preferredRecordingType(includeAudio = false) {
  const candidates = [
    ...(includeAudio ? [
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=vp8,opus",
    ] : []),
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
    "video/mp4",
  ];
  return candidates.find((type) => window.MediaRecorder.isTypeSupported?.(type)) || "";
}

async function mixReplayAudioTracks(sharedTracks, microphoneTracks) {
  const sources = [
    ...sharedTracks.map((track) => ({ track, gain: 0.55 })),
    ...microphoneTracks.map((track) => ({ track, gain: 0.8 })),
  ];
  if (!sources.length) return { track: null, context: null, nodes: [] };
  if (sources.length === 1) {
    return { track: sources[0].track, context: null, nodes: [] };
  }
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (typeof AudioContextClass !== "function") {
    throw new Error("This browser cannot combine shared audio with the presenter microphone.");
  }
  const context = new AudioContextClass();
  const destination = context.createMediaStreamDestination();
  const nodes = [];
  try {
    sources.forEach(({ track, gain }) => {
      const source = context.createMediaStreamSource(new MediaStream([track]));
      const gainNode = context.createGain();
      gainNode.gain.value = gain;
      source.connect(gainNode);
      gainNode.connect(destination);
      nodes.push(source, gainNode);
    });
    await context.resume();
    const [mixedTrack] = destination.stream.getAudioTracks();
    if (!mixedTrack) throw new Error("The replay audio mixer did not produce an audio track.");
    return { track: mixedTrack, context, nodes: [...nodes, destination] };
  } catch (error) {
    nodes.forEach((node) => {
      try { node.disconnect?.(); } catch (_) { /* The mixer is already detached. */ }
    });
    await context.close().catch(() => {});
    throw error;
  }
}

async function releaseRecordingAudioMixer() {
  const context = state.recordingAudioContext;
  const mixedTrack = state.recordingMixedAudioTrack;
  state.recordingAudioNodes.forEach((node) => {
    try { node.disconnect?.(); } catch (_) { /* The mixer is already detached. */ }
  });
  state.recordingAudioNodes = [];
  state.recordingAudioContext = null;
  state.recordingMixedAudioTrack = null;
  mixedTrack?.stop();
  if (context && context.state !== "closed") await context.close().catch(() => {});
}

async function startLocalReplayRecording() {
  if (!state.stream || typeof window.MediaRecorder !== "function") {
    throw new Error("Local replay is not available in this browser.");
  }
  const videoTracks = state.stream.getVideoTracks();
  const sharedAudioTracks = state.stream.getAudioTracks().filter((track) => track.readyState === "live");
  const microphoneTracks = (state.presenterMicrophoneStream?.getAudioTracks() || [])
    .filter((track) => track.readyState === "live");
  const mixedAudio = await mixReplayAudioTracks(sharedAudioTracks, microphoneTracks);
  state.recordingAudioContext = mixedAudio.context;
  state.recordingAudioNodes = mixedAudio.nodes;
  state.recordingMixedAudioTrack = mixedAudio.context ? mixedAudio.track : null;
  const audioTracks = mixedAudio.track ? [mixedAudio.track] : [];
  const includeAudio = audioTracks.length > 0;
  const mimeType = preferredRecordingType(includeAudio);
  const options = { videoBitsPerSecond: 2_000_000 };
  if (includeAudio) options.audioBitsPerSecond = 128_000;
  if (mimeType) options.mimeType = mimeType;
  const chunks = [];
  const replayStream = new MediaStream([...videoTracks, ...audioTracks]);
  const recorder = new window.MediaRecorder(replayStream, options);
  let settled = false;
  let settleRecording;
  state.recordingStopPromise = new Promise((resolve) => { settleRecording = resolve; });
  const settle = (error = null) => {
    if (settled) return;
    settled = true;
    const type = recorder.mimeType || mimeType || "video/webm";
    settleRecording({ blob: new Blob(chunks, { type }), error });
  };
  recorder.addEventListener("dataavailable", (event) => {
    if (event.data?.size) chunks.push(event.data);
  });
  recorder.addEventListener("stop", () => settle(), { once: true });
  recorder.addEventListener("error", (event) => {
    settle(event.error || new Error("The local replay recording stopped unexpectedly."));
  }, { once: true });
  recorder.start(1000);
  state.mediaRecorder = recorder;
  state.recordingChunks = chunks;
  state.recordingStartedAt = performance.now();
  state.recordingAudioCaptured = includeAudio;
  state.recordingSharedAudioCaptured = sharedAudioTracks.length > 0;
  state.recordingMicrophoneCaptured = microphoneTracks.length > 0;
}

async function finalizeLocalReplayRecording() {
  const recorder = state.mediaRecorder;
  const stopped = state.recordingStopPromise;
  if (!recorder || !stopped) return null;
  if (recorder.state !== "inactive") recorder.stop();
  const result = await stopped;
  const durationSeconds = Math.max((performance.now() - state.recordingStartedAt) / 1000, 0);
  const timelineOffsetSeconds = Math.max((state.startedAt - state.recordingStartedAt) / 1000, 0);
  const audioCaptured = state.recordingAudioCaptured;
  const sharedAudioCaptured = state.recordingSharedAudioCaptured;
  const microphoneCaptured = state.recordingMicrophoneCaptured;
  state.mediaRecorder = null;
  state.recordingStopPromise = null;
  state.recordingChunks = [];
  state.recordingAudioCaptured = false;
  state.recordingSharedAudioCaptured = false;
  state.recordingMicrophoneCaptured = false;
  await releaseRecordingAudioMixer();
  stopPresenterMicrophone();
  if (result.error) throw result.error;
  if (!result.blob?.size) throw new Error("The local replay recording was empty and was not saved.");
  return {
    blob: result.blob,
    durationSeconds,
    timelineOffsetSeconds,
    audioCaptured,
    sharedAudioCaptured,
    microphoneCaptured,
  };
}

async function uploadLocalReplayRecording(recording) {
  if (!recording) return null;
  const extension = recording.blob.type.startsWith("video/mp4") ? "mp4" : "webm";
  const form = new FormData();
  form.append("file", recording.blob, `review_recording.${extension}`);
  form.append("duration_seconds", recording.durationSeconds.toFixed(3));
  form.append("timeline_offset_seconds", recording.timelineOffsetSeconds.toFixed(3));
  form.append("audio_captured", String(Boolean(recording.audioCaptured)));
  form.append("shared_audio_captured", String(Boolean(recording.sharedAudioCaptured)));
  form.append("microphone_captured", String(Boolean(recording.microphoneCaptured)));
  form.append("crop_x", String(state.crop.x));
  form.append("crop_y", String(state.crop.y));
  form.append("crop_width", String(state.crop.width));
  form.append("crop_height", String(state.crop.height));
  return api(`/api/sessions/${encodeURIComponent(state.sessionId)}/recording`, {
    method: "POST",
    body: form,
  });
}

function discardLocalReplayRecording() {
  const recorder = state.mediaRecorder;
  if (recorder && recorder.state !== "inactive") {
    try { recorder.stop(); } catch (_) { /* The capture is being discarded. */ }
  }
  state.recordingEnabled = false;
  state.mediaRecorder = null;
  state.recordingChunks = [];
  state.recordingStopPromise = null;
  state.recordingStartedAt = 0;
  state.recordingAudioCaptured = false;
  state.recordingSharedAudioCaptured = false;
  state.recordingMicrophoneCaptured = false;
  releaseRecordingAudioMixer();
  stopPresenterMicrophone();
  byId("recordingIndicator").hidden = true;
}

function startDemoSession() {
  state.demo = true;
  state.sessionId = "demo";
  state.recordingEnabled = false;
  beginLiveSession(true);
}

function beginLiveSession(demo) {
  state.demo = demo;
  state.paused = false;
  state.startedAt = performance.now();
  state.timeline = [];
  state.latestPeople = [];
  state.latestRoom = null;
  state.lastSampleAt = 0;
  state.demoTick = 0;
  byId("stageMessage").hidden = true;
  byId("recordingIndicator").hidden = demo || !state.recordingEnabled;
  byId("endSessionCopy").textContent = state.recordingEnabled
    ? "ATTENTRIX will stop capture, save the selected local replay tracks on this computer, and prepare the report."
    : "ATTENTRIX will stop window capture and prepare the local session report.";
  updatePauseButton(false);
  byId("liveStatusText").textContent = demo ? "Guided demo" : "Live";
  showScreen("live");
  startClock();
  startGalleryRenderer();
  if (demo) {
    runDemoTick();
    state.demoTimer = window.setInterval(runDemoTick, 1100);
  } else {
    scheduleAnalysis(100);
  }
}

function startSemanticTransport() {
  stopSemanticTransport();
  if (!state.sessionId || state.demo) return;
  state.semanticClient = new SemanticTransportClient(state.sessionId, (snapshot) => {
    state.semanticSnapshot = snapshot;
  });
  state.semanticClient.start();
}

function stopSemanticTransport() {
  state.semanticClient?.stop();
  state.semanticClient = null;
  state.semanticSnapshot = null;
}

function startClock() {
  window.clearInterval(state.clockTimer);
  updateClock();
  state.clockTimer = window.setInterval(() => {
    updateClock();
    updateFreshness();
  }, 500);
}

function updateClock() {
  const elapsed = state.startedAt ? (performance.now() - state.startedAt) / 1000 : 0;
  byId("sessionTimer").textContent = formatDuration(elapsed);
}

function startGalleryRenderer() {
  cancelAnimationFrame(state.renderFrame);
  let lastDraw = 0;
  const render = (time) => {
    if (time - lastDraw >= 50) {
      drawCurrentGallery(time);
      lastDraw = time;
    }
    if (state.screen === "live") state.renderFrame = requestAnimationFrame(render);
  };
  state.renderFrame = requestAnimationFrame(render);
}

function drawCurrentGallery(time = performance.now()) {
  if (state.screen !== "live") return;
  drawGallery(byId("galleryCanvas"), {
    source: byId("liveCaptureSource"),
    crop: state.crop,
    people: state.latestPeople,
    expectedParticipants: state.demo
      ? DEMO_PARTICIPANT_COUNT
      : Math.max(state.latestPeople.length, 1),
    demo: state.demo,
    time,
  });
}

function runDemoTick() {
  if (state.paused || state.screen !== "live") return;
  const elapsed = (performance.now() - state.startedAt) / 1000;
  state.latestPeople = demoPeople(state.demoTick);
  state.latestRoom = aggregatePeople(state.latestPeople, DEMO_PARTICIPANT_COUNT, elapsed);
  state.timeline = [...state.timeline, state.latestRoom];
  state.lastSampleAt = performance.now();
  state.demoTick += 1;
  updateLivePanel();
}

function scheduleAnalysis(delay = 1500) {
  window.clearTimeout(state.analysisTimer);
  if (state.demo || state.paused || state.screen !== "live" || !state.stream) return;
  state.analysisTimer = window.setTimeout(runAnalysis, delay);
}

async function runAnalysis() {
  if (state.analysisInFlight || state.paused || !state.stream || state.screen !== "live") return;
  const cycleStartedAt = performance.now();
  const analysisIntervalMs = state.analysisIntervalMs;
  state.analysisInFlight = true;
  let settleAnalysis;
  state.analysisIdlePromise = new Promise((resolve) => {
    settleAnalysis = resolve;
  });
  try {
    const blob = await captureGalleryFrame();
    const elapsed = (performance.now() - state.startedAt) / 1000;
    const form = new FormData();
    form.append("file", blob, "gallery.jpg");
    form.append("captured_at", String(elapsed));
    form.append("page_index", "1");
    const sample = await api(`/api/sessions/${encodeURIComponent(state.sessionId)}/frame`, { method: "POST", body: form });
    state.latestPeople = Array.isArray(sample.people) ? sample.people : [];
    state.latestRoom = sample.room || null;
    state.timeline = [...state.timeline, sample.room].filter(Boolean);
    state.lastSampleAt = performance.now();
    updateLivePanel();
    byId("stageMessage").hidden = true;
  } catch (error) {
    byId("stageMessage").textContent = `Live analysis paused: ${readableError(error)}`;
    byId("stageMessage").hidden = false;
  } finally {
    state.analysisInFlight = false;
    settleAnalysis?.();
    state.analysisIdlePromise = null;
    const elapsedMs = performance.now() - cycleStartedAt;
    scheduleAnalysis(Math.max(0, analysisIntervalMs - elapsedMs));
  }
}

function captureGalleryFrame() {
  const video = byId("liveCaptureSource");
  const canvas = byId("processingCanvas");
  const cropWidth = video.videoWidth * state.crop.width;
  const cropHeight = video.videoHeight * state.crop.height;
  const scale = Math.min(1, 1440 / Math.max(cropWidth, 1));
  canvas.width = Math.max(1, Math.round(cropWidth * scale));
  canvas.height = Math.max(1, Math.round(cropHeight * scale));
  const context = canvas.getContext("2d", { alpha: false, desynchronized: true });
  if (!context) throw new Error("This browser could not prepare the gallery canvas.");
  context.drawImage(
    video,
    video.videoWidth * state.crop.x,
    video.videoHeight * state.crop.y,
    cropWidth,
    cropHeight,
    0,
    0,
    canvas.width,
    canvas.height,
  );
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error("Could not prepare the gallery frame.")), "image/jpeg", 0.82);
  });
}

async function analyzeUploadedRecording() {
  if (!state.uploadFile) {
    showToast("Choose a meeting recording first.", "error");
    setRecordingStep(1);
    return;
  }
  if (state.uploadCrop.width < 0.08 || state.uploadCrop.height < 0.08) {
    showToast("Frame a larger participant area before analyzing.", "error");
    return;
  }
  const button = byId("startRecordingAnalysisButton");
  button.disabled = true;
  const preview = byId("uploadPreview");
  preview.pause();
  const canvas = byId("recordingAnalysisPreview");
  canvas.width = Math.min(1280, preview.videoWidth);
  canvas.height = Math.round(canvas.width * preview.videoHeight / (preview.videoWidth || 1));
  if (preview.readyState >= 2 && canvas.height) {
    canvas.getContext("2d")?.drawImage(preview, 0, 0, canvas.width, canvas.height);
  }
  setRecordingStep(3);
  updateRecordingAnalysisProgress(
    0,
    "Saving the recording locally",
    "The analysis will move to ATTENTRIX after this one-time upload.",
    0,
  );
  try {
    const created = await api("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        participant_count_mode: "auto",
        capture_interval_seconds: AUTO_ANALYSIS_INTERVAL_SECONDS,
        source: "uploaded_recording",
        store_video: true,
      }),
    });
    state.sessionId = created.session_id;
    const analysisSessionId = state.sessionId;
    updateRecordingAnalysisProgress(
      4,
      "Saving the recording locally",
      "Keep this tab open until the upload finishes.",
      0,
    );
    await uploadSelectedRecording();
    const job = await api(
      `/api/sessions/${encodeURIComponent(analysisSessionId)}/recording-analysis/start`,
      { method: "POST" },
    );
    state.sessionId = "";
    releaseUploadPreview();
    trackBackgroundAnalysis(analysisSessionId, job, true);
  } catch (error) {
    showToast(readableError(error), "error");
    setRecordingStep(2);
  } finally {
    button.disabled = false;
  }
}

async function uploadSelectedRecording() {
  const file = state.uploadFile;
  if (!file) throw new Error("The selected recording is no longer available.");
  const contentType = recordingContentType(file);
  if (!contentType) throw new Error("Choose an MP4 or WebM meeting recording.");
  const extension = SUPPORTED_RECORDING_TYPES[contentType];
  const media = file.slice(0, file.size, contentType);
  const form = new FormData();
  form.append("file", media, `meeting.${extension}`);
  form.append("duration_seconds", state.uploadDuration.toFixed(3));
  form.append("timeline_offset_seconds", "0");
  form.append("crop_x", String(state.uploadCrop.x));
  form.append("crop_y", String(state.uploadCrop.y));
  form.append("crop_width", String(state.uploadCrop.width));
  form.append("crop_height", String(state.uploadCrop.height));
  return api(`/api/sessions/${encodeURIComponent(state.sessionId)}/recording`, {
    method: "POST",
    body: form,
  });
}

function trackBackgroundAnalysis(sessionId, status, autoOpenReport) {
  state.recordingAnalysisSessionId = String(sessionId || "");
  state.recordingAnalysisStatus = status || null;
  state.recordingAnalysisAutoOpen = Boolean(autoOpenReport);
  state.recordingAnalysisPreviewRevision = 0;
  persistBackgroundAnalysis();
  renderRecordingAnalysisStatus(status);
  scheduleBackgroundAnalysisPoll(120);
}

async function restoreBackgroundAnalysis() {
  let sessionId = "";
  try {
    sessionId = String(
      window.localStorage.getItem(ACTIVE_RECORDING_ANALYSIS_KEY) ||
        window.localStorage.getItem(LEGACY_ACTIVE_RECORDING_ANALYSIS_KEY) ||
        "",
    );
  } catch (_) {
    return;
  }
  if (!sessionId) return;
  state.recordingAnalysisSessionId = sessionId;
  try {
    const status = await api(
      `/api/sessions/${encodeURIComponent(sessionId)}/recording-analysis`,
    );
    state.recordingAnalysisStatus = status;
    renderRecordingAnalysisStatus(status);
    if (["queued", "running"].includes(String(status.status))) {
      scheduleBackgroundAnalysisPoll(600);
    }
  } catch (_) {
    clearTrackedRecordingAnalysis();
  }
}

function persistBackgroundAnalysis() {
  try {
    if (state.recordingAnalysisSessionId) {
      window.localStorage.setItem(
        ACTIVE_RECORDING_ANALYSIS_KEY,
        state.recordingAnalysisSessionId,
      );
    } else {
      window.localStorage.removeItem(ACTIVE_RECORDING_ANALYSIS_KEY);
    }
  } catch (_) {
    // Polling still works for the current page even if storage is unavailable.
  }
}

function scheduleBackgroundAnalysisPoll(delayMs = 1000) {
  window.clearTimeout(state.recordingAnalysisPollTimer);
  if (!state.recordingAnalysisSessionId) return;
  state.recordingAnalysisPollTimer = window.setTimeout(() => {
    pollBackgroundAnalysis().catch((error) => {
      showToast(`Recording progress could not refresh: ${readableError(error)}`, "error");
      scheduleBackgroundAnalysisPoll(2000);
    });
  }, delayMs);
}

async function pollBackgroundAnalysis() {
  const sessionId = state.recordingAnalysisSessionId;
  if (!sessionId) return;
  const status = await api(
    `/api/sessions/${encodeURIComponent(sessionId)}/recording-analysis`,
  );
  if (sessionId !== state.recordingAnalysisSessionId) return;
  state.recordingAnalysisStatus = status;
  renderRecordingAnalysisStatus(status);
  const current = String(status.status || "");
  if (["queued", "running"].includes(current)) {
    scheduleBackgroundAnalysisPoll(document.hidden ? 1800 : 800);
    return;
  }
  if (
    current === "completed"
    && state.recordingAnalysisAutoOpen
    && state.screen === "recording"
  ) {
    state.recordingAnalysisAutoOpen = false;
    await openRecordingAnalysisReport(sessionId);
  } else if (current === "completed") {
    state.recordingAnalysisAutoOpen = false;
  }
}

function renderRecordingAnalysisStatus(status) {
  if (!status) return;
  const percent = clamp(Number(status.progress_percent || 0), 0, 100);
  const current = String(status.status || "");
  const phase = String(status.phase || "Recording analysis");
  const message = String(status.message || "ATTENTRIX is working locally.");
  const capturedAt = Number(status.captured_at || 0);
  updateRecordingAnalysisProgress(percent, phase, message, capturedAt);

  const notice = byId("backgroundAnalysisNotice");
  notice.hidden = false;
  notice.dataset.status = current;
  byId("backgroundAnalysisTitle").textContent = current === "completed"
    ? "Recording report ready"
    : current === "failed" || current === "interrupted"
      ? "Recording analysis stopped"
      : phase;
  byId("backgroundAnalysisCopy").textContent = message;
  byId("backgroundAnalysisPercent").textContent = `${Math.round(percent)}%`;
  setProgressValue(byId("backgroundAnalysisProgress"), percent);
  const openButton = byId("backgroundAnalysisOpenButton");
  setButtonLabel(
    openButton,
    current === "completed" ? "Review results" : "View progress",
  );
  openButton.disabled = false;
  byId("backgroundAnalysisDismissButton").hidden = ![
    "completed",
    "failed",
    "interrupted",
  ].includes(current);

  const revision = Number(status.preview_revision || 0);
  if (
    state.screen === "recording"
    && revision > state.recordingAnalysisPreviewRevision
  ) {
    state.recordingAnalysisPreviewRevision = revision;
    refreshRecordingAnalysisPreview(
      state.recordingAnalysisSessionId,
      revision,
    ).catch(() => {
      // Progress remains useful if a preview frame cannot be painted.
    });
  }
}

async function refreshRecordingAnalysisPreview(sessionId, revision) {
  const response = await fetch(
    `/api/sessions/${encodeURIComponent(sessionId)}/recording-analysis/preview?v=${encodeURIComponent(revision)}`,
    { cache: "no-store" },
  );
  if (!response.ok) return;
  const blob = await response.blob();
  const objectUrl = URL.createObjectURL(blob);
  try {
    const image = new Image();
    image.src = objectUrl;
    await image.decode();
    if (sessionId !== state.recordingAnalysisSessionId || revision !== state.recordingAnalysisPreviewRevision) return;
    const canvas = byId("recordingAnalysisPreview");
    canvas.width = Math.max(image.naturalWidth, 1);
    canvas.height = Math.max(image.naturalHeight, 1);
    canvas.getContext("2d", { alpha: false })?.drawImage(image, 0, 0);
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

async function openTrackedRecordingAnalysis() {
  const sessionId = state.recordingAnalysisSessionId;
  const status = state.recordingAnalysisStatus;
  if (!sessionId || !status) return;
  if (String(status.status) === "completed") {
    await openRecordingAnalysisReport(sessionId);
    return;
  }
  resetSessionState();
  showScreen("recording");
  state.recordingAnalysisAutoOpen = backgroundAnalysisActive();
  setRecordingStep(3);
  renderRecordingAnalysisStatus(status);
}

async function openRecordingAnalysisReport(sessionId) {
  const report = await api(
    `/api/sessions/${encodeURIComponent(sessionId)}/report`,
  );
  state.sessionId = sessionId;
  state.demo = false;
  renderReport(report);
  showScreen("report");
}

function clearTrackedRecordingAnalysis() {
  window.clearTimeout(state.recordingAnalysisPollTimer);
  state.recordingAnalysisPollTimer = 0;
  state.recordingAnalysisSessionId = "";
  state.recordingAnalysisStatus = null;
  state.recordingAnalysisPreviewRevision = 0;
  state.recordingAnalysisAutoOpen = false;
  persistBackgroundAnalysis();
  byId("backgroundAnalysisNotice").hidden = true;
}

function backgroundAnalysisActive() {
  return ["queued", "running"].includes(
    String(state.recordingAnalysisStatus?.status || ""),
  );
}

function updateRecordingAnalysisProgress(percent, phase, status, capturedAt) {
  const safePercent = clamp(percent, 0, 100);
  setProgressValue(byId("recordingAnalysisProgress"), safePercent);
  byId("recordingAnalysisPercent").textContent = `${Math.round(safePercent)}%`;
  byId("recordingAnalysisPhase").textContent = phase;
  byId("recordingAnalysisStatus").textContent = status;
  byId("recordingAnalysisTime").textContent = formatDuration(capturedAt);
}

function setProgressValue(element, percent) {
  const safePercent = clamp(percent, 0, 100);
  const roundedPercent = Math.round(safePercent);
  element.value = safePercent;
  element.setAttribute("value", String(safePercent));
  element.setAttribute("aria-valuenow", String(safePercent));
  element.setAttribute("aria-valuetext", `${roundedPercent}%`);
  element.textContent = `${roundedPercent}%`;
}

function updateLivePanel() {
  const room = state.latestRoom || {};
  const combinedFollowing = Number(room.following_rate || 0);
  const highlyEngaged = Number(room.highly_engaged_rate || 0);
  const following = room.engaged_rate == null
    ? Math.max(combinedFollowing - highlyEngaged, 0)
    : Number(room.engaged_rate || 0);
  const confusion = Number(room.confusion_rate || 0);
  const drift = Number(room.attention_drift_rate || 0);
  byId("roomTitle").textContent = room.title || "Waiting for a visible cue";
  byId("roomMessage").textContent = room.message || "Keep the Zoom gallery visible while ATTENTRIX looks again.";
  document.querySelector(".room-guidance").dataset.action = room.action || "observe";
  updateMetric("highlyEngaged", highlyEngaged);
  updateMetric("following", following);
  updateMetric("confusion", confusion);
  updateMetric("drift", drift);
  const measurable = Number(room.measurable_people || 0);
  const currentVisible = Number(room.current_visible_people ?? measurable);
  const recentCues = Number(room.recent_cue_people || 0);
  byId("coverageValue").textContent = recentCues > 0
    ? `${currentVisible} visible · ${recentCues} recent`
    : `${currentVisible} visible`;
  byId("participantCountValue").textContent = String(currentVisible);
  renderParticipantList(byId("participantList"), state.latestPeople);
  updateFreshness();
}

function updateMetric(name, value) {
  byId(`${name}Value`).textContent = percentage.format(clamp(value, 0, 1));
  byId(`${name}Bar`).style.width = `${clamp(value, 0, 1) * 100}%`;
}

function updateFreshness() {
  const badge = byId("freshnessBadge");
  if (!state.lastSampleAt) {
    badge.textContent = "Waiting";
    return;
  }
  const age = (performance.now() - state.lastSampleAt) / 1000;
  if (age < 4) badge.textContent = "Current";
  else if (age < 10) badge.textContent = `${Math.round(age)}s old`;
  else badge.textContent = "Stale";
}

function togglePause() {
  state.paused = !state.paused;
  if (state.mediaRecorder?.state === "recording" && state.paused) {
    state.mediaRecorder.pause();
  } else if (state.mediaRecorder?.state === "paused" && !state.paused) {
    state.mediaRecorder.resume();
  }
  updatePauseButton(state.paused);
  byId("liveStatusText").textContent = state.paused ? "Paused" : state.demo ? "Guided demo" : "Live";
  byId("stageMessage").textContent = "Live analysis is paused.";
  byId("stageMessage").hidden = !state.paused;
  if (!state.paused && !state.demo) scheduleAnalysis(100);
}

function updatePauseButton(paused) {
  const button = byId("pauseSessionButton");
  setButtonLabel(button, paused ? "Resume" : "Pause");
  button.classList.toggle("button-pause", !paused);
  button.classList.toggle("button-resume", paused);
  button.setAttribute("aria-pressed", String(paused));
}

async function endSession() {
  byId("endSessionButton").disabled = true;
  setButtonLabel(byId("endSessionButton"), state.recordingEnabled ? "Saving review..." : "Finishing...");
  clearLiveTimers();
  let report;
  let recordingError = null;
  try {
    if (state.demo) {
      report = {
        session_id: "demo",
        status: "finished",
        summary: summarizeDemoSamples(state.timeline, DEMO_PARTICIPANT_COUNT),
        timeline: state.timeline,
      };
    } else {
      let recording = null;
      if (state.recordingEnabled) {
        try {
          recording = await finalizeLocalReplayRecording();
        } catch (error) {
          recordingError = error;
        }
      }
      stopMedia();
      await waitForLiveAnalysisIdle();
      if (recording) {
        try {
          await uploadLocalReplayRecording(recording);
        } catch (error) {
          recordingError = error;
        }
      }
      const semanticClient = state.semanticClient;
      report = await api(`/api/sessions/${encodeURIComponent(state.sessionId)}/finish`, {
        method: "POST",
        timeoutMs: 30000,
      });
      await semanticClient?.waitForClose();
      try {
        const semanticMetrics = await api(
          `/api/sessions/${encodeURIComponent(state.sessionId)}/semantic/metrics`,
        );
        report = { ...report, semantic_transport: semanticMetrics };
      } catch (error) {
        console.warn("ATTENTRIX could not refresh the final semantic transport receipt.", error);
      }
    }
    stopSemanticTransport();
    stopMedia();
    renderReport(report);
    showScreen("report");
    if (recordingError) {
      showToast(`Session report saved, but review video was not saved: ${readableError(recordingError)}`, "error");
    }
  } catch (error) {
    showToast(readableError(error), "error");
  } finally {
    byId("endSessionButton").disabled = false;
    setButtonLabel(byId("endSessionButton"), "End session");
  }
}

function renderReport(report) {
  const summary = report.summary || {};
  const timeline = Array.isArray(report.timeline) ? report.timeline : [];
  const duration = Number(summary.duration_seconds || 0);
  byId("reportTitle").textContent = `Session overview | ${formatDuration(duration)}`;
  byId("reportSubtitle").textContent = state.demo
    ? "Guided demo complete. Start a live session to create an exportable local report."
    : "A room-level summary of the visible attention cues collected during this session.";
  const averageHighlyEngaged = Number(summary.average_highly_engaged_rate || 0);
  const averageCombinedFollowing = Number(summary.average_following_rate || 0);
  const averageFollowing = summary.average_engaged_rate == null
    ? Math.max(averageCombinedFollowing - averageHighlyEngaged, 0)
    : Number(summary.average_engaged_rate || 0);
  byId("reportHighlyEngaged").textContent = percentage.format(averageHighlyEngaged);
  byId("reportFollowing").textContent = percentage.format(averageFollowing);
  byId("reportConfusion").textContent = percentage.format(Number(summary.average_confusion_rate || 0));
  byId("reportDrift").textContent = percentage.format(Number(summary.average_attention_drift_rate || 0));
  byId("reportCoverage").textContent = formatCueCount(Number(
    summary.average_current_visible_people ?? summary.average_measurable_people ?? 0,
  ));
  const validSamples = Number(summary.valid_sample_count ?? summary.sample_count ?? 0);
  const totalSamples = Number(summary.sample_count || 0);
  byId("reportSamples").textContent = validSamples === totalSamples
    ? String(totalSamples)
    : `${validSamples} of ${totalSamples}`;
  byId("reportDuration").textContent = formatDuration(duration);
  byId("reportPeakConfusion").textContent = percentage.format(Number(summary.peak_confusion_rate || 0));
  byId("reportPeakDrift").textContent = percentage.format(Number(summary.peak_attention_drift_rate || 0));
  const actionCopy = reportActionCopy(summary.dominant_action);
  byId("reportActionTitle").textContent = actionCopy.title;
  byId("reportActionText").textContent = actionCopy.message;
  const videoRetained = Boolean(report.privacy?.video_retained);
  const uploadedRecording = report.settings?.source === "uploaded_recording";
  const sharedAudioCaptured = Boolean(report.privacy?.shared_audio_captured);
  const microphoneCaptured = Boolean(report.privacy?.microphone_captured);
  byId("reportAudioPrivacy").textContent = uploadedRecording
    ? "Source audio retained if present, not analyzed"
    : sharedAudioCaptured && microphoneCaptured
      ? "Shared audio and presenter microphone saved locally, not analyzed"
      : microphoneCaptured
        ? "Presenter microphone saved locally, not analyzed"
        : sharedAudioCaptured
          ? "Shared audio saved locally, not analyzed"
          : "No replay audio retained";
  byId("reportVideoPrivacy").textContent = videoRetained
    ? uploadedRecording
      ? "Uploaded recording saved locally"
      : "Review video saved locally"
    : "No video retained";
  byId("reportIdentityPrivacy").textContent = uploadedRecording
    ? "No identity data extracted"
    : "No participant names stored";
  byId("downloadCsvButton").hidden = state.demo;
  byId("downloadJsonButton").hidden = state.demo;
  const semantic = report.semantic_transport || null;
  const semanticVisible = !state.demo && !uploadedRecording && Boolean(semantic);
  byId("semanticChannelReceipt").hidden = !semanticVisible;
  byId("downloadTransportButton").hidden = !semanticVisible;
  if (semanticVisible) {
    const hasCueData = Number(semantic.source_person_observations || 0) > 0;
    const reduction = semantic.payload_reduction_fraction_vs_full == null
      ? Number.NaN
      : Number(semantic.payload_reduction_fraction_vs_full);
    const agreement = semantic.sample_exact_semantic_agreement == null
      ? Number.NaN
      : Number(semantic.sample_exact_semantic_agreement);
    const latency = semantic.client_latency_ms_p50 == null
      ? Number.NaN
      : Number(semantic.client_latency_ms_p50);
    byId("reportSemanticReduction").textContent = !hasCueData
      ? "No cue data"
      : Number.isFinite(reduction)
      ? percentage.format(reduction)
      : "Not measured";
    byId("reportSemanticAgreement").textContent = !hasCueData
      ? "No cue data"
      : Number.isFinite(agreement)
      ? percentage.format(agreement)
      : "Not measured";
    byId("reportSemanticLatency").textContent = Number.isFinite(latency)
      ? `${latency.toFixed(1)} ms`
      : "Not measured";
  }
  if (!state.demo) {
    const root = `/api/sessions/${encodeURIComponent(report.session_id)}/export/`;
    byId("downloadCsvButton").href = `${root}participant_timeline.csv`;
    byId("downloadJsonButton").href = `${root}summary.json`;
    byId("downloadTransportButton").href = `${root}semantic_transport_summary.json`;
  }
  state.reportTimeline = timeline;
  requestAnimationFrame(() => drawReportChart(byId("reportChart"), state.reportTimeline));
  hideSessionReplay();
  if (
    !state.demo
    && videoRetained
    && state.productFeatures.session_replay
    && report.session_id
  ) {
    loadSessionReplay(report.session_id).catch((error) => {
      hideSessionReplay();
      showToast(`The report is ready, but replay could not open: ${readableError(error)}`, "error");
    });
  }
}

async function loadSessionReplay(sessionId) {
  const payload = await api(`/api/sessions/${encodeURIComponent(sessionId)}/review`);
  state.replayPayload = payload;
  setReportChartInteractive(true);
  const section = byId("reportReplaySection");
  const video = byId("reportReplayVideo");
  section.hidden = false;
  video.src = payload.recording_url;
  video.load();
  const duration = Number(payload.recording?.duration_seconds || 0);
  byId("reportReplayTimelineMid").textContent = formatDuration(duration / 2);
  byId("reportReplayTimelineEnd").textContent = formatDuration(duration);
  prepareReplayTimeline();
}

function prepareReplayTimeline() {
  const payload = state.replayPayload;
  const video = byId("reportReplayVideo");
  if (!payload) return;
  const offset = Number(payload.recording?.timeline_offset_seconds || 0);
  const measuredDuration = Number(video.duration);
  const duration = Number.isFinite(measuredDuration) && measuredDuration > 0
    ? measuredDuration
    : Number(payload.recording?.duration_seconds || 0);
  const timedSamples = (Array.isArray(payload.samples) ? payload.samples : []).map((sample) => ({
    ...sample,
    captured_at: Number(sample.captured_at || 0) + offset,
  }));
  state.replayCursor = renderReplayTimeline(
    byId("reportReplayTimeline"),
    timedSamples,
    duration,
    (time) => {
      video.currentTime = clamp(time, 0, duration);
      updateReplayAtTime(video.currentTime);
    },
  );
}

function updateReplayAtTime(videoTime) {
  const payload = state.replayPayload;
  if (!payload) return;
  const samples = Array.isArray(payload.samples) ? payload.samples : [];
  const offset = Number(payload.recording?.timeline_offset_seconds || 0);
  const signalTime = replayAnalysisTime(videoTime, offset);
  const reportPlayheadTime = signalTime;
  const sample = nearestReplaySample(samples, signalTime);
  const duration = Math.max(
    Number.isFinite(Number(byId("reportReplayVideo").duration))
      ? Number(byId("reportReplayVideo").duration)
      : Number(payload.recording?.duration_seconds || 0),
    0.1,
  );
  if (state.replayCursor) {
    state.replayCursor.style.left = `${clamp(Number(videoTime || 0) / duration, 0, 1) * 100}%`;
  }
  drawReportChart(byId("reportChart"), state.reportTimeline, reportPlayheadTime);
  byId("reportChart").setAttribute("aria-valuenow", String(Math.max(signalTime, 0)));
  byId("reportReplayTime").textContent = formatDuration(videoTime);
  if (!sample) {
    byId("reportReplaySampleStatus").textContent = "No visible cue at this moment";
    renderReplayOverlay(byId("reportReplayOverlay"), [], payload.recording?.analysis_crop);
    renderParticipantList(byId("reportReplayParticipantList"), []);
    return;
  }
  const room = sample.room || {};
  const people = Array.isArray(sample.people) ? sample.people : [];
  const combinedFollowing = Number(room.following_rate || 0);
  const highlyEngaged = Number(room.highly_engaged_rate || 0);
  const following = room.engaged_rate == null
    ? Math.max(combinedFollowing - highlyEngaged, 0)
    : Number(room.engaged_rate || 0);
  byId("reportReplayRoomTitle").textContent = room.title || "Waiting for a visible cue";
  byId("reportReplayRoomMessage").textContent =
    room.message || "Use this moment alongside your knowledge of the meeting.";
  byId("reportReplayInsight").dataset.action = room.action || "observe";
  byId("reportReplayHighlyEngaged").textContent = percentage.format(highlyEngaged);
  byId("reportReplayFollowing").textContent = percentage.format(following);
  byId("reportReplayConfused").textContent =
    percentage.format(Number(room.confusion_rate || 0));
  byId("reportReplayDrift").textContent =
    percentage.format(Number(room.attention_drift_rate || 0));
  const visiblePeople = people.filter((person) => person.visible_now !== false);
  byId("reportReplayParticipantCount").textContent = String(visiblePeople.length);
  byId("reportReplaySampleStatus").textContent =
    `Cue sampled at ${formatDuration(Number(sample.captured_at || 0) + offset)} \u00b7 ${visiblePeople.length} visible`;
  renderReplayOverlay(
    byId("reportReplayOverlay"),
    visiblePeople,
    payload.recording?.analysis_crop,
  );
  renderParticipantList(byId("reportReplayParticipantList"), people);
}

function nearestReplaySample(samples, targetTime) {
  if (!samples.length) return null;
  let low = 0;
  let high = samples.length - 1;
  while (low <= high) {
    const middle = Math.floor((low + high) / 2);
    const value = Number(samples[middle]?.captured_at || 0);
    if (value < targetTime) low = middle + 1;
    else high = middle - 1;
  }
  const before = samples[Math.max(0, low - 1)];
  const after = samples[Math.min(samples.length - 1, low)];
  return Math.abs(Number(before?.captured_at || 0) - targetTime)
    <= Math.abs(Number(after?.captured_at || 0) - targetTime)
    ? before
    : after;
}

function hideSessionReplay() {
  state.replayPayload = null;
  state.replayCursor = null;
  setReportChartInteractive(false);
  if (state.reportTimeline.length) {
    drawReportChart(byId("reportChart"), state.reportTimeline);
  }
  byId("reportReplaySection").hidden = true;
  byId("reportReplayOverlay").replaceChildren();
  byId("reportReplayTimeline").replaceChildren();
  const video = byId("reportReplayVideo");
  video.pause();
  video.removeAttribute("src");
  video.load();
}

function redrawReportChart() {
  if (state.screen !== "report" || !state.reportTimeline.length) return;
  requestAnimationFrame(() => {
    const canvas = byId("reportChart");
    const savedPlayhead = Number(canvas.dataset.playheadTime);
    drawReportChart(
      canvas,
      state.reportTimeline,
      Number.isFinite(savedPlayhead) ? savedPlayhead : null,
    );
  });
}

function reportActionCopy(action) {
  const copy = {
    continue: { title: "Steady room signal", message: "Most measurable cues supported continuing at the current pace." },
    clarify: { title: "Confusion appeared in visible cues", message: "The measured moments make a brief understanding check useful." },
    re_engage: { title: "Drift appeared in visible cues", message: "The measured moments make a response or pace change worth considering." },
    monitor: { title: "The room changed over time", message: "No single presenter action dominated the full session." },
    observe: { title: "No stable room pattern", message: "Visible cues were too brief to form a session-level pattern." },
  };
  return copy[action] || copy.monitor;
}

async function api(path, options = {}) {
  const { timeoutMs = 0, ...fetchOptions } = options;
  const controller = timeoutMs > 0 ? new AbortController() : null;
  const timeout = controller
    ? window.setTimeout(() => controller.abort(), timeoutMs)
    : 0;
  let response;
  try {
    response = await fetch(path, {
      ...fetchOptions,
      signal: controller?.signal,
    });
  } catch (error) {
    if (controller?.signal.aborted) {
      throw new Error(
        "ATTENTRIX is taking longer than expected. Keep the app open and try again in a moment.",
      );
    }
    throw error;
  } finally {
    window.clearTimeout(timeout);
  }
  if (!response.ok) {
    let message = response.statusText || "Request failed.";
    try {
      const payload = await response.json();
      message = payload.detail || message;
    } catch (_) {
      // The HTTP status remains the fallback message.
    }
    throw new Error(message);
  }
  return response.json();
}

function resetSessionState() {
  clearLiveTimers();
  stopSemanticTransport();
  stopMedia();
  releaseUploadPreview();
  hideSessionReplay();
  state.sessionId = "";
  state.demo = false;
  state.paused = false;
  state.startedAt = 0;
  state.latestPeople = [];
  state.latestRoom = null;
  state.lastSampleAt = 0;
  state.analysisIntervalMs = AUTO_ANALYSIS_INTERVAL_SECONDS * 1000;
  state.timeline = [];
  state.reportTimeline = [];
  state.crop = { x: 0, y: 0, width: 1, height: 1 };
  state.uploadCrop = { x: 0, y: 0, width: 1, height: 1 };
  state.uploadCropDrag = null;
  state.recordingEnabled = false;
  state.mediaRecorder = null;
  state.recordingChunks = [];
  state.recordingStopPromise = null;
  state.recordingStartedAt = 0;
  state.recordingAudioCaptured = false;
  state.recordingSharedAudioCaptured = false;
  state.recordingMicrophoneCaptured = false;
  state.recordingAudioContext = null;
  state.recordingAudioNodes = [];
  state.recordingMixedAudioTrack = null;
  state.presenterMicrophoneStream = null;
  state.captureAudioAvailable = false;
  byId("retainReviewVideo").checked = false;
  byId("retainPresenterMicrophone").checked = false;
  updateRecordingChoice();
  byId("demoCallout").hidden = true;
  byId("recordingFileInput").value = "";
  byId("recordingFileSummary").hidden = true;
  updateRecordingAnalysisProgress(0, "Preparing the local model", "The first model check can take a moment.", 0);
  byId("captureStatus").textContent = "Waiting for a Zoom window.";
  renderCropSelection();
  renderUploadCropSelection();
}

function clearLiveTimers() {
  window.clearTimeout(state.analysisTimer);
  window.clearInterval(state.clockTimer);
  window.clearInterval(state.demoTimer);
  cancelAnimationFrame(state.renderFrame);
}

async function waitForLiveAnalysisIdle(timeoutMs = 45000) {
  const pending = state.analysisIdlePromise;
  if (!pending) return;
  let timeout = 0;
  const settled = await Promise.race([
    pending.then(() => true),
    new Promise((resolve) => {
      timeout = window.setTimeout(() => resolve(false), timeoutMs);
    }),
  ]);
  window.clearTimeout(timeout);
  if (!settled) {
    throw new Error(
      "The final video frame is still being analyzed. Keep ATTENTRIX open and try ending the session again in a moment.",
    );
  }
}

function stopMedia() {
  discardLocalReplayRecording();
  state.stream?.getTracks().forEach((track) => track.stop());
  state.stream = null;
  ["capturePreview", "liveCaptureSource"].forEach((id) => {
    const video = byId(id);
    if (video) video.srcObject = null;
  });
}

function releaseUploadPreview() {
  const preview = byId("uploadPreview");
  preview?.pause();
  if (preview) {
    preview.removeAttribute("src");
    preview.load();
  }
  if (state.uploadObjectUrl) URL.revokeObjectURL(state.uploadObjectUrl);
  state.uploadFile = null;
  state.uploadObjectUrl = "";
  state.uploadDuration = 0;
}

function showToast(message, kind = "info") {
  const toast = byId("toast");
  toast.textContent = message;
  toast.dataset.kind = kind;
  toast.hidden = false;
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => { toast.hidden = true; }, 4200);
}

function readableError(error) {
  return error instanceof Error ? error.message : String(error || "Something went wrong.");
}

function waitForVideoMetadata(video) {
  if (video.readyState >= 1 && Number.isFinite(video.duration)) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      cleanup();
      reject(new Error("The recording took too long to open."));
    }, 15000);
    const cleanup = () => {
      window.clearTimeout(timeout);
      video.removeEventListener("loadedmetadata", loaded);
      video.removeEventListener("error", failed);
    };
    const loaded = () => {
      cleanup();
      resolve();
    };
    const failed = () => {
      cleanup();
      reject(new Error("This browser could not open the recording."));
    };
    video.addEventListener("loadedmetadata", loaded, { once: true });
    video.addEventListener("error", failed, { once: true });
  });
}

async function resolveVideoDuration(video) {
  if (Number.isFinite(video.duration) && video.duration > 0) return video.duration;
  const duration = await new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      cleanup();
      reject(new Error("ATTENTRIX could not determine the recording duration."));
    }, 12000);
    const cleanup = () => {
      window.clearTimeout(timeout);
      video.removeEventListener("durationchange", changed);
      video.removeEventListener("timeupdate", changed);
      video.removeEventListener("seeked", changed);
      video.removeEventListener("error", failed);
    };
    const changed = () => {
      if (!Number.isFinite(video.duration) || video.duration <= 0) return;
      const value = video.duration;
      cleanup();
      resolve(value);
    };
    const failed = () => {
      cleanup();
      reject(new Error("This browser could not read the recording timeline."));
    };
    video.addEventListener("durationchange", changed);
    video.addEventListener("timeupdate", changed);
    video.addEventListener("seeked", changed);
    video.addEventListener("error", failed, { once: true });
    video.currentTime = Number.MAX_SAFE_INTEGER;
  });
  video.currentTime = 0;
  return duration;
}

function seekVideo(video, targetSeconds) {
  const target = clamp(targetSeconds, 0, Math.max(state.uploadDuration, 0));
  if (Math.abs(Number(video.currentTime || 0) - target) < 0.025 && video.readyState >= 2) {
    return waitForDecodedFrame(video);
  }
  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      cleanup();
      reject(new Error(`The recording could not seek to ${formatDuration(target)}.`));
    }, 15000);
    const cleanup = () => {
      window.clearTimeout(timeout);
      video.removeEventListener("seeked", ready);
      video.removeEventListener("error", failed);
    };
    const ready = async () => {
      cleanup();
      await waitForDecodedFrame(video);
      resolve();
    };
    const failed = () => {
      cleanup();
      reject(new Error("The recording could not be decoded at this moment."));
    };
    video.addEventListener("seeked", ready, { once: true });
    video.addEventListener("error", failed, { once: true });
    video.currentTime = target;
  });
}

function waitForDecodedFrame(video) {
  if (!video.paused && typeof video.requestVideoFrameCallback === "function") {
    return new Promise((resolve) => video.requestVideoFrameCallback(() => resolve()));
  }
  return new Promise((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
  });
}

function formatDuration(seconds) {
  const safe = Math.max(0, Math.round(Number(seconds) || 0));
  return `${String(Math.floor(safe / 60)).padStart(2, "0")}:${String(safe % 60).padStart(2, "0")}`;
}

function formatFileSize(bytes) {
  const value = Math.max(Number(bytes) || 0, 0);
  if (value < 1024) return `${Math.round(value)} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KB`;
  if (value < 1024 ** 3) return `${(value / 1024 ** 2).toFixed(1)} MB`;
  return `${(value / 1024 ** 3).toFixed(1)} GB`;
}

function formatCueCount(value) {
  const safe = Math.max(0, Number(value) || 0);
  return safe === 1 ? "1.0" : safe.toFixed(1);
}

function clamp(value, minimum, maximum) {
  return Math.min(Math.max(Number(value) || 0, minimum), maximum);
}
