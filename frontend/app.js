const { invoke, Channel } = window.__TAURI__.core;

// --- DOM refs ---
const startStopBtn       = document.getElementById("start-stop");
const settingsBtn        = document.getElementById("settings-btn");
const currentFrameEl     = document.getElementById("current-frame");
const prevFrameEl        = document.getElementById("prev-frame");
const diffInfoEl         = document.getElementById("diff-info");

diffInfoEl.addEventListener("click", (e) => {
  if (e.target.id === "diff-value") {
    navigator.clipboard.writeText(e.target.textContent);
  }
});
const toggleSubtitleBtn  = document.getElementById("toggle-subtitle");
const statusPhaseEl      = document.getElementById("status-phase");
const statusTimerEl      = document.getElementById("status-timer");
const modalOverlay       = document.getElementById("modal-overlay");
const modalCancel        = document.getElementById("modal-cancel");
const modalOk            = document.getElementById("modal-ok");
const vlmProviderSelect      = document.getElementById("cfg-vlm-provider");
const vlmModelInput          = document.getElementById("cfg-vlm-model");
const vlmModelCombo          = document.getElementById("vlm-model-combo");
const vlmModelDropdown       = document.getElementById("vlm-model-dropdown");
const vlmModelOverridesInput = document.getElementById("cfg-vlm-model-overrides");
const vlmOverridesDetails    = document.getElementById("vlm-overrides-details");
const imageDetailRow         = document.getElementById("local-image-detail");
const imageDetailSelect      = document.getElementById("cfg-image-detail");
const ttsVoiceInput      = document.getElementById("cfg-tts-voice");
const ttsVoiceCombo      = document.getElementById("tts-voice-combo");
const ttsVoiceDropdown   = document.getElementById("tts-voice-dropdown");
const preScreenshotInput    = document.getElementById("cfg-pre-screenshot-delay");
const diffThreshInput    = document.getElementById("cfg-diff-threshold");
const diffMeasureSelect  = document.getElementById("cfg-diff-measure");
const maxHistoryInput    = document.getElementById("cfg-max-history");
const geminiKeyInput        = document.getElementById("cfg-gemini-key");
const openaiKeyInput        = document.getElementById("cfg-openai-key");
const openaiBaseUrlInput    = document.getElementById("cfg-openai-base-url");
const openaiCompatKeyInput  = document.getElementById("cfg-openai-compat-key");
const volumeInput        = document.getElementById("cfg-volume");
const volumePctEl        = document.getElementById("cfg-volume-pct");
const barVolumeInput     = document.getElementById("bar-volume");
const barMuteBtn         = document.getElementById("bar-mute");
const splashEl           = document.getElementById("splash");
const splashStatusEl     = document.getElementById("splash-status");
const leftPanelEl        = document.getElementById("left-panel");
const subtitlePanelEl    = document.getElementById("subtitle-panel");
const subtitleRowDivider = document.getElementById("subtitle-row-divider");
const cfgSubtitleMode    = document.getElementById("cfg-subtitle-mode");
const cfgBgColor         = document.getElementById("cfg-bg-color");
const cfgBgPreview       = document.getElementById("cfg-bg-preview");
const cfgFgColor         = document.getElementById("cfg-fg-color");
const cfgFgPreview       = document.getElementById("cfg-fg-preview");
const cfgSubtitleVpos     = document.getElementById("cfg-subtitle-vpos");
const cfgSubtitleVposNum  = document.getElementById("cfg-subtitle-vpos-num");
const cfgSubtitleFont     = document.getElementById("cfg-subtitle-font");
const cfgSubtitleLines    = document.getElementById("cfg-subtitle-lines");
const cfgHighlightEnabled = document.getElementById("cfg-highlight-enabled");
const cfgHlColor          = document.getElementById("cfg-hl-color");
const cfgAutoplay         = document.getElementById("cfg-autoplay");
const cfgHlPreview        = document.getElementById("cfg-hl-preview");
const cfgAvatarModel        = document.getElementById("cfg-avatar-model");
const cfgIdleToDance        = document.getElementById("cfg-idle-to-dance");
const avatarModelComboBtn   = document.getElementById("avatar-model-combo-btn");
const avatarModelDropdown   = document.getElementById("avatar-model-dropdown");
const openModelFolderBtn    = document.getElementById("open-model-folder-btn");
const dropOverlay           = document.getElementById("drop-overlay");
const cfgPromptset       = document.getElementById("cfg-promptset");
const promptsetComboBtn  = document.getElementById("promptset-combo-btn");
const promptsetDropdown  = document.getElementById("promptset-dropdown");
const promptsetLoad      = document.getElementById("promptset-load");
const promptsetSave      = document.getElementById("promptset-save");
const promptsetDelete    = document.getElementById("promptset-delete");
const cfgSystemPrompt    = document.getElementById("cfg-system-prompt");
const cfgPromptText      = document.getElementById("cfg-prompt");
const cfgFirstPrompt     = document.getElementById("cfg-first-prompt");
const cfgHistoryPrompt   = document.getElementById("cfg-history-prompt");
const cfgCompactPrompt   = document.getElementById("cfg-compact-prompt");
const cfgVoicePrompt     = document.getElementById("cfg-voice-prompt");
const cfgGreetingPrompt  = document.getElementById("cfg-greeting-prompt");
const cfgFarewellPrompt  = document.getElementById("cfg-farewell-prompt");
const cfgLonelyPrompt    = document.getElementById("cfg-lonely-prompt");
const cfgAcknowledgements = document.getElementById("cfg-acknowledgements");

// Voice tab (settings modal)
const cfgVoiceActivation = document.getElementById("cfg-voice-activation");
const cfgVoiceHotkey     = document.getElementById("cfg-voice-hotkey");
const voiceHotkeyRecord  = document.getElementById("voice-hotkey-record");
const voiceHotkeyClear   = document.getElementById("voice-hotkey-clear");
const cfgVoiceEnd        = document.getElementById("cfg-voice-end");
const cfgVoiceThreshold  = document.getElementById("cfg-voice-threshold");
const cfgVoiceThresholdDb = document.getElementById("cfg-voice-threshold-db");
const cfgVoiceBargeIn    = document.getElementById("cfg-voice-barge-in");
const cfgVoiceDevice     = document.getElementById("cfg-voice-device");
const cfgVoiceLanguage   = document.getElementById("cfg-voice-language");
const cfgVoiceCapture    = document.getElementById("cfg-voice-capture");
const cfgVoiceModel      = document.getElementById("cfg-voice-model");
const cfgVoiceUseGpu     = document.getElementById("cfg-voice-use-gpu");
const voiceAsrStatus     = document.getElementById("voice-asr-status");
const voicePttSettings   = document.getElementById("voice-ptt-settings");
const voiceThresholdSettings = document.getElementById("voice-threshold-settings");
const voiceMeter         = document.getElementById("voice-meter");
const voiceMeterFill     = document.getElementById("voice-meter-fill");
const voiceMeterMark     = document.getElementById("voice-meter-mark");

// Capture section (settings modal)
const cfgMonitorSelect   = document.getElementById("cfg-monitor");
const cfgClipX           = document.getElementById("cfg-clip-x");
const cfgClipY           = document.getElementById("cfg-clip-y");
const cfgClipW           = document.getElementById("cfg-clip-w");
const cfgClipH           = document.getElementById("cfg-clip-h");
const cfgPickRegionBtn   = document.getElementById("cfg-pick-region");
const cfgClearClipBtn    = document.getElementById("cfg-clear-clip");

// Picker modal
const pickerOverlay      = document.getElementById("picker-overlay");
const pickerCanvasWrap   = document.getElementById("picker-canvas-wrap");
const pickerCanvas       = document.getElementById("picker-canvas");
const pickerLoadingEl    = document.getElementById("picker-loading");
const pickerCursorPos    = document.getElementById("picker-cursor-pos");
const pickerZoomEl       = document.getElementById("picker-zoom-level");
const pickerZoomInBtn    = document.getElementById("picker-zoom-in");
const pickerZoomOutBtn   = document.getElementById("picker-zoom-out");
const pickerFitBtn       = document.getElementById("picker-fit-btn");
const piX                = document.getElementById("pi-x");
const piY                = document.getElementById("pi-y");
const piW                = document.getElementById("pi-w");
const piH                = document.getElementById("pi-h");
const pickerCancelBtn    = document.getElementById("picker-cancel");
const pickerApplyBtn     = document.getElementById("picker-apply");

// --- App state ---
let selectedMonitorIdx = parseInt(localStorage.getItem("lpc_monitor") ?? "0", 10);
let selectedClip = (() => {
  try { return JSON.parse(localStorage.getItem("lpc_clip") ?? ""); } catch { return null; }
})();

let volume = parseFloat(localStorage.getItem("lpc_volume") ?? "1");
let preMuteVolume = null;
barVolumeInput.value = volume;

let running = false;
let subtitlesVisible = true;
let subtitleMode = localStorage.getItem("lpc_subtitle_mode") ?? "overlay";
let bgColor = localStorage.getItem("lpc_bg_color") ?? "#000000";
let fgColor = localStorage.getItem("lpc_fg_color") ?? "#ffffff";
let currentConfig = {};
let vlmCatalogue = {};
let ttsVoices = [];
let promptsetNames = [];
let currentPromptsetName = "default";
let avatarModelNames = [];
// Strip "user/" prefix for display while keeping the full name as the value.
function _toModelCandidates(names) {
  return names.map(n => n.startsWith("user/") ? { name: n, display_name: n.slice(5) } : n);
}
let autoplay = localStorage.getItem("lpc_autoplay") === "1";

let currentFrameUrl = null;

// All three must be true before the UI is usable.
let configReceived = false;
let modelsReceived = false;
let backendReady    = false;
let _modelsReady    = false;   // vlm + tts only; pregen status does not affect this
let _stopPending    = false;   // true from user-Stop until walk-off animation completes

function checkReady() {
  // Settings must stay reachable even if the VLM/TTS model failed to load
  // (e.g. missing API key or dependency), so the user can fix the config —
  // only the connection to the backend process itself gates the splash/settings.
  const connected = configReceived && modelsReceived;
  const ready = connected && backendReady;
  startStopBtn.disabled = !ready || _stopPending;
  settingsBtn.disabled  = !connected;
  if (connected) dismissSplash();
  if (ready && !running) {
    if (autoplay) {
      startStopBtn.click();
    } else {
      setPhase("Idle", "none");
    }
  } else if (connected && !_modelsReady && running) {
    stopCycle();
  } else if (connected && !running && !currentConfig.vlm_provider) {
    setPhase("Select a VLM model in Settings", "none");
  }
}

function setRunning(value) {
  running = value;
  if (running) {
    startStopBtn.innerHTML = "&#9208;";
    startStopBtn.title = "Stop";
    startStopBtn.classList.add("running");
    invoke("inhibit_screensaver").catch(() => {});
  } else {
    startStopBtn.innerHTML = "&#9205;";
    startStopBtn.title = "Start";
    startStopBtn.classList.remove("running");
    invoke("allow_screensaver").catch(() => {});
  }
}

// Audio queue state
let audioQueue = [];
let ttsAllReceived = false;
let isPlaying = false;
let currentAudio = null;
let _currentAudioGen = -1;
// True from first chunk of a batch until sendSpeechEnded, to gate "Synthesizing" phase
let firstChunkReceived = false;

// System audio queue (welcome / farewell / lonely messages)
let systemAudioQueue = [];
let systemTtsAllReceived = false;
let systemPlaying = false;
let currentSystemAudio = null;
let _systemTagTimer = null;
let _systemTtsCancelled = false;

let _startCycleTimer = null;
// True from Play until the backend has been told to start the cycle. The
// backend reports `running: false` until then, which must not be taken for
// a stop.
let _cycleStartPending = false;

let _subtitleTimer = null;

// Emotion tag scheduling state (tags persist across chunks of one speech act)
let _tags = [];
let _tagIdx = 0;

function _clearSubtitleTimer() {
  if (_subtitleTimer !== null) { clearInterval(_subtitleTimer); _subtitleTimer = null; }
}

function _startSubtitleTimer() {
  _clearSubtitleTimer();
  _subtitleTimer = setInterval(() => {
    if (!currentAudio) return;
    const t = currentAudio.currentTime;
    window.tickSubtitle?.(t);
    // Emotion tags hold until replaced, so just apply each in order as its time passes.
    while (_tagIdx < _tags.length && _tags[_tagIdx].time <= t) {
      window.setEmotion?.(_tags[_tagIdx].name);
      _tagIdx++;
    }
  }, 50);
}

// --- Status / timer ---
let timerInterval = null;
let timerStart = null;
let timerEnd = null; // null = countup, timestamp = countdown target

let splashDismissed = false;
function dismissSplash() {
  if (splashDismissed) return;
  splashDismissed = true;
  splashEl.classList.add("splash-gone");
}

// The last status set by setPhase, and whether a backend progress message
// (load_progress) has replaced it since, so it can be put back when the
// backend is ready again.
let lastPhase = null;
let progressShown = false;

function restorePhaseAfterProgress() {
  if (!progressShown || !lastPhase) return;
  const { label, mode, durationMs, at } = lastPhase;
  if (mode === "down") {
    const left = durationMs - (Date.now() - at);
    setPhase(label, left > 0 ? "down" : "none", Math.max(left, 0));
  } else {
    setPhase(label, mode);
    if (mode === "up") timerStart = at;
  }
}

function setPhase(label, mode = "up", durationMs = 0) {
  lastPhase = { label, mode, durationMs, at: Date.now() };
  progressShown = false;
  statusPhaseEl.textContent = label;
  splashStatusEl.textContent = label;
  clearInterval(timerInterval);

  if (mode === "none") {
    statusTimerEl.textContent = "";
    return;
  }

  timerStart = Date.now();
  timerEnd = mode === "down" ? timerStart + durationMs : null;

  timerInterval = setInterval(() => {
    const now = Date.now();
    if (timerEnd !== null) {
      const remaining = Math.max(0, timerEnd - now) / 1000;
      statusTimerEl.textContent = remaining.toFixed(1) + "s";
      if (remaining <= 0) {
        clearInterval(timerInterval);
        statusTimerEl.textContent = "";
      }
    } else {
      statusTimerEl.textContent = ((now - timerStart) / 1000).toFixed(1) + "s";
    }
  }, 100);
}

// --- Backend connection ---
// Everything the backend sends on its own initiative arrives on one Tauri
// channel, in order. Calling `connect` again (a page reload) replaces it.
async function connectBackend() {
  const events = new Channel();
  events.onmessage = (data) => {
    console.debug("[backend <-]", data);
    handleMessage(data);
  };
  configReceived = false;
  modelsReceived = false;
  backendReady   = false;
  setRunning(false);
  checkReady();
  setPhase("Initializing…", "up");
  initAvatarOnce();
  try {
    await invoke("connect", { events });
  } catch (e) {
    reportError(e);
  }
  offerOldPythonRemoval();
}

// Versions before 0.2.0 ran a Python backend with its own multi-GB environment.
// Offered once; "Keep" is remembered by the backend and ends the offer.
const oldPythonBanner = document.getElementById("old-python-banner");
const oldPythonText   = document.getElementById("old-python-text");
let oldPythonOffered  = false;

async function offerOldPythonRemoval() {
  if (oldPythonOffered) return;
  oldPythonOffered = true;
  let bytes = null;
  try {
    bytes = await invoke("old_python_env");
  } catch (e) {
    console.warn("old_python_env failed", e);
  }
  if (bytes == null) return;
  const size = bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
  oldPythonText.textContent = `The Python environment of the previous version is still on disk (${size}). It is no longer used. Delete it?`;
  oldPythonBanner.classList.remove("hidden");
}

for (const [id, keep] of [["old-python-delete", false], ["old-python-keep", true]]) {
  document.getElementById(id).addEventListener("click", async () => {
    try {
      await invoke("answer_old_python_env", { keep });
      oldPythonBanner.classList.add("hidden");
    } catch (e) {
      reportError(e);
    }
  });
}

// About section of Settings
const aboutText = document.getElementById("about-text");
window.__TAURI__.app.getVersion()
  .then(v => { aboutText.textContent = `Interactive Live Commentary Assistant ${v}`; })
  .catch(() => {});
document.getElementById("licenses-btn").addEventListener("click", () => {
  invoke("open_licenses").catch(reportError);
});

// Shows a failed command the way an `error` event from the backend is shown.
function reportError(e) {
  handleMessage({ type: "error", message: String(e) });
}

// --- Message handler ---
function handleMessage(data) {
  switch (data.type) {
    case "frame": {
      // A voice turn's screenshot was shown when it was taken (voice_frame): `shown`.
      _previewBackup = null;
      if (!data.shown) {
        showFrame(data.url, data.push);
        if (data.diff !== undefined) {
          diffInfoEl.innerHTML = `${data.measure.toUpperCase()}  Δ=<span id="diff-value" title="Click to copy">${data.diff}</span>`;
          diffInfoEl.classList.remove("hidden");
        } else {
          diffInfoEl.classList.add("hidden");
        }
      }
      firstChunkReceived = false;
      if (data.gen !== undefined) _currentAudioGen = data.gen;
      // Every screenshot sends a frame, also one that is then skipped, so this comes
      // every few seconds while the screen is idle: only stop what is playing. A
      // system message that is speaking keeps its subtitle, lip-sync and emotion.
      if (isPlaying || audioQueue.length > 0) resetAudio();
      _voiceTurnActive = false;
      setPhase(_heardText ? `Answering “${_heardText}”` : "Describing…", "up");
      _heardText = null;
      break;
    }
    case "chunk":
      if (data.source === 'system') {
        enqueueSystemChunk(data);
      } else if (running) {
        if (data.gen !== undefined && data.gen !== _currentAudioGen) break;
        if (!firstChunkReceived) {
          firstChunkReceived = true;
          setPhase("Synthesizing…", "up");
          window.onFrameAccepted?.();
        }
        enqueueChunk(data);
      }
      break;

    case "system_tts_done":
      if (_systemTtsCancelled) {
        _systemTtsCancelled = false;
        systemTtsAllReceived = false;
        break;
      }
      systemTtsAllReceived = true;
      if (!systemPlaying && systemAudioQueue.length === 0) {
        systemTtsAllReceived = false;
        window.systemAudioEnded?.();
      }
      break;

    case "tts_done":
      if (running) {
        if (data.gen !== undefined && data.gen !== _currentAudioGen) break;
        ttsAllReceived = true;
        if (!isPlaying && audioQueue.length === 0) sendSpeechEnded();
      }
      break;

    case "take_screenshot":
      if (running) scheduleScreenshot();
      break;

    case "skipped":
      setPhase(`Skipped  Δ=${data.diff}`, "none");
      window.onFrameSkipped?.();
      break;

    case "busy":
      setPhase("Busy", "none");
      break;

    case "error":
      setPhase(`Error: ${data.message}`, "none");
      console.error("[backend]", data.message);
      break;

    case "notice":
      // Not an error: shown in the status line until the next phase replaces it.
      setPhase(data.message, "none");
      console.warn("[backend]", data.message);
      break;

    case "ready_state":
      backendReady = data.ready;
      _modelsReady = (data.vlm ?? true) && (data.tts ?? true);
      if (typeof data.running === "boolean" && data.running !== running && !_cycleStartPending) {
        setRunning(data.running);
      }
      checkReady();
      if (data.ready) restorePhaseAfterProgress();
      break;

    case "model_loading":
      if (!running) setPhase("Initializing…", "up");
      checkReady();
      break;

    case "load_progress":
      clearInterval(timerInterval);
      timerInterval = null;
      statusPhaseEl.textContent = data.message;
      statusTimerEl.textContent = "";
      progressShown = true;
      break;

    case "download_progress": {
      if (data.file === "CUDA backend") {
        // Started from Settings, which shows its own progress.
        const pct = data.total ? Math.round(data.downloaded / data.total * 100) : 0;
        cudaHint.textContent = `Downloading the CUDA backend… ${pct}% (${(data.downloaded / 1e6).toFixed(0)} MB)`;
        break;
      }
      // Stop the countup timer so it doesn't overwrite these values.
      clearInterval(timerInterval);
      timerInterval = null;
      const pct = Math.round(data.downloaded / data.total * 100);
      statusPhaseEl.textContent = `Downloading ${data.file}`;
      if (data.total >= 1_000_000) {
        const mb = (data.downloaded / 1e6).toFixed(0);
        const totalMb = (data.total / 1e6).toFixed(0);
        statusTimerEl.textContent = `${pct}%  ${mb}/${totalMb} MB`;
      } else {
        // Small total = file count bar, not bytes.
        statusTimerEl.textContent = `${pct}%`;
      }
      break;
    }

    case "model_ready":
      break;

    case "config":
      currentConfig = data.data ?? {};
      configReceived = true;
      window.setIdleToDanceSecs?.(currentConfig.idle_to_dance_secs ?? 180);
      checkReady();
      break;

    case "models":
      vlmCatalogue = data.vlm ?? {};
      ttsVoices = (data.tts ?? []).map((t) => t.voice);
      modelsReceived = true;
      checkReady();
      break;

    case "promptset_loaded":
      currentPromptsetName = data.name;
      if (data.names) { promptsetNames = data.names; }
      cfgPromptset.value     = data.name;
      cfgSystemPrompt.value  = data.fields?.system_prompt ?? "";
      cfgPromptText.value    = data.fields?.prompt ?? "";
      cfgFirstPrompt.value   = data.fields?.first_prompt ?? "";
      cfgHistoryPrompt.value = data.fields?.history_prompt ?? "";
      cfgCompactPrompt.value = data.fields?.compact_prompt ?? "";
      cfgVoicePrompt.value   = data.fields?.voice_prompt ?? "";
      cfgGreetingPrompt.value = data.fields?.greeting_prompt ?? "";
      cfgFarewellPrompt.value = data.fields?.farewell_prompt ?? "";
      cfgLonelyPrompt.value   = data.fields?.lonely_prompt ?? "";
      cfgAcknowledgements.value = (data.fields?.acknowledgements ?? []).join("\n");
      _updatePromptsetBtns();
      break;

    case "promptsets":
      promptsetNames = data.names ?? [];
      break;

    // Voice input: the backend interrupts the avatar and runs the turn; this is what
    // the page has to do about it.
    case "voice_listening":
      restorePreview();   // the screenshot of a turn that was replaced by this one
      _voiceTurnActive = true;
      _heardText = null;
      cancelScreenshotTimer();
      resetAudio();
      // A system message that is playing or waiting is cut too; cancelSystemTts also
      // swallows the next system chunks, so only when there is something to cut.
      if (systemPlaying || systemAudioQueue.length > 0) window.cancelSystemTts?.();
      setPhase("Listening…", "up");
      break;

    case "voice_capture":
      if (running) takeScreenshot(data.turn);
      break;

    case "voice_transcribing":
      setPhase("Transcribing…", "up");
      // The user has finished speaking: say something short while that is under way. It is
      // stored audio, played at once, and nothing in the pipeline waits for it. Nothing is
      // said if there are no acknowledgements. Reset as the synthesis callback does, so that
      // an earlier cancelSystemTts doesn't swallow these chunks.
      if (running) {
        _systemTtsCancelled = false;
        invoke("play_system_message", { name: "acknowledgement" }).catch(() => window.systemAudioEnded?.());
      }
      break;

    case "voice_transcript":
      _heardText = data.text;
      setPhase(`You said: “${data.text}”`, "none");
      break;

    case "voice_frame":
      // The voice turn's screenshot, as soon as it is taken, while the speech is still being
      // transcribed. The model hasn't seen it yet; if the turn comes to nothing, what was
      // shown before goes back (restorePreview).
      if (!_previewBackup) {
        _previewBackup = {
          current: currentFrameUrl,
          prev: prevFrameEl.getAttribute("src"),
          prevHidden: prevFrameEl.classList.contains("hidden"),
          currentHidden: currentFrameEl.classList.contains("hidden"),
          diffHtml: diffInfoEl.innerHTML,
          diffHidden: diffInfoEl.classList.contains("hidden"),
          pushed: !!(data.push && currentFrameUrl),   // the shown frame moves to the previous slot
        };
      }
      showFrame(data.url, data.push);
      diffInfoEl.classList.add("hidden");   // a voice turn has no difference value
      break;

    case "voice_empty":
      // Nothing was understood (or it failed): the avatar goes on as before.
      restorePreview();
      _voiceTurnActive = false;
      _heardText = null;
      if (running) scheduleScreenshot();
      break;

    case "voice_level":
      updateVoiceMeter(data.db);
      break;
  }
}

// Makes `url` the current frame; with `push`, the frame shown so far becomes the previous one.
function showFrame(url, push) {
  const pushed = push && currentFrameUrl;
  if (pushed) {
    prevFrameEl.src = currentFrameUrl;
    prevFrameEl.classList.remove("hidden");
  }
  currentFrameUrl = url;
  currentFrameEl.src = url;
  currentFrameEl.classList.remove("hidden");
  // The old frame slides down into the previous slot, over the new one fading in.
  if (pushed) slideFrom(prevFrameEl, currentFrameEl.getBoundingClientRect().top);
  fadeIn(currentFrameEl);
}

// --- Frame animations. The panels are already in their final state when these start; they
// only draw the way there (current above previous, so "down" is current -> previous).
const FRAME_ANIMATION_MS = 350;
const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// `el` appears to come from where its top edge was at `fromTop`, above the other images.
function slideFrom(el, fromTop) {
  const dy = fromTop - el.getBoundingClientRect().top;
  if (!dy || reducedMotion()) return;
  el.style.zIndex = "3";
  el.animate([{ transform: `translateY(${dy}px)` }, { transform: "none" }],
             { duration: FRAME_ANIMATION_MS, easing: "ease-out" })
    .finished.catch(() => {}).then(() => { el.style.zIndex = ""; });
}

function fadeIn(el) {
  if (!reducedMotion()) el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: FRAME_ANIMATION_MS });
}

// Fades out a copy of what `el` shows now, left behind when `el` is about to change.
function fadeOutCopy(el) {
  if (reducedMotion() || el.classList.contains("hidden") || !el.getAttribute("src")) return;
  const panel = el.parentElement;
  const p = panel.getBoundingClientRect();
  const r = el.getBoundingClientRect();
  const ghost = el.cloneNode();
  ghost.removeAttribute("id");
  Object.assign(ghost.style, {
    position: "absolute", margin: "0", zIndex: "1", pointerEvents: "none",
    left: `${r.left - p.left - panel.clientLeft}px`, top: `${r.top - p.top - panel.clientTop}px`,
    width: `${r.width}px`, height: `${r.height}px`,
  });
  panel.append(ghost);
  ghost.animate([{ opacity: 1 }, { opacity: 0 }], { duration: FRAME_ANIMATION_MS })
    .finished.catch(() => {}).then(() => ghost.remove());
}

// What the frame panels showed before a voice turn's screenshot was put up early, kept until
// the turn is described (then the screenshot stays) or comes to nothing (then this goes back).
let _previewBackup = null;

function restorePreview() {
  const b = _previewBackup;
  if (!b) return;
  _previewBackup = null;
  // The way the screenshot went in, backwards: the frame in the previous slot slides back up,
  // and the turn's screenshot fades out under it.
  const previousTop = prevFrameEl.getBoundingClientRect().top;
  if (b.pushed) fadeOutCopy(currentFrameEl);
  currentFrameUrl = b.current;
  if (b.current) currentFrameEl.src = b.current; else currentFrameEl.removeAttribute("src");
  currentFrameEl.classList.toggle("hidden", b.currentHidden);
  if (b.prev) prevFrameEl.src = b.prev; else prevFrameEl.removeAttribute("src");
  prevFrameEl.classList.toggle("hidden", b.prevHidden);
  diffInfoEl.innerHTML = b.diffHtml;
  diffInfoEl.classList.toggle("hidden", b.diffHidden);
  if (b.pushed) slideFrom(currentFrameEl, previousTop);
}

// --- Voice input state
let _voiceTurnActive = false;   // from voice_listening until its frame (or voice_empty, or Stop)
let _heardText = null;          // what the user said, until the frame that answers it

// --- Audio queue ---
function resetAudio() {
  if (currentAudio) {
    currentAudio.pause();
    currentAudio.src = "";
    currentAudio = null;
  }
  audioQueue = [];
  ttsAllReceived = false;
  isPlaying = false;
  _clearSubtitleTimer();
  window.clearSubtitle?.();
  _tags = [];
  _tagIdx = 0;
  window.setLipSyncData?.([], null);
  window.setEmotion?.(null);
  // A system message that was waiting for this audio can go now.
  if (systemAudioQueue.length > 0 && !systemPlaying) playNextSystemAudio();
}

function enqueueChunk({ audio_url, text, phonemes, words, tags }) {
  audioQueue.push({
    audio_url,
    text,
    timeline: buildTimeline(phonemes ?? []),
    words: words ?? null,
    tags: tags ?? [],
  });
  if (!isPlaying) playNext();
}

function playNext() {
  _clearSubtitleTimer();
  if (systemPlaying) {
    isPlaying = false;
    return;
  }
  // A system message that arrived while a description chunk was playing waits
  // for that chunk to end, then goes first (see playNextSystemAudio).
  if (systemAudioQueue.length > 0) {
    isPlaying = false;
    currentAudio = null;
    playNextSystemAudio();
    return;
  }
  if (audioQueue.length === 0) {
    isPlaying = false;
    currentAudio = null;
    window.clearSubtitle?.();
    _tags = [];
    _tagIdx = 0;
    window.setLipSyncData?.([], null);
    window.setEmotion?.(null);
    if (ttsAllReceived) sendSpeechEnded();
    return;
  }
  isPlaying = true;
  const { audio_url, text, timeline, words, tags } = audioQueue.shift();
  _tags = tags;
  _tagIdx = 0;
  window.setSubtitleChunk?.(words, text);
  const audio = new Audio(audio_url);
  audio.volume = volume;
  currentAudio = audio;
  window.setLipSyncData?.(timeline, audio);
  _startSubtitleTimer();
  audio.addEventListener("ended", playNext);
  audio.addEventListener("error", playNext);
  audio.play().catch(playNext);
}

function sendSpeechEnded() {
  ttsAllReceived = false;
  window.clearSubtitle?.();
  scheduleScreenshot();
}

// The next screenshot of the normal cycle, after the configured delay. At most one
// is pending; a voice turn cancels it, and does not let a new one start before it
// has been answered.
let _screenshotTimer = null;

function scheduleScreenshot() {
  clearTimeout(_screenshotTimer);
  const delayMs = (currentConfig.pre_screenshot_delay ?? 2.0) * 1000;
  setPhase("Screenshot in", "down", delayMs);
  _screenshotTimer = setTimeout(() => {
    _screenshotTimer = null;
    if (running && !_voiceTurnActive) takeScreenshot();
  }, delayMs);
}

function cancelScreenshotTimer() {
  clearTimeout(_screenshotTimer);
  _screenshotTimer = null;
}

function enqueueSystemChunk({ audio_url, phonemes, tags, text, words }) {
  if (_systemTtsCancelled) return;
  systemAudioQueue.push({
    audio_url,
    timeline: buildTimeline(phonemes ?? []),
    tags: tags ?? [],
    text: text ?? '',
    words: words ?? null,
  });
  if (!systemPlaying) playNextSystemAudio();
}

function playNextSystemAudio() {
  if (_systemTagTimer !== null) { clearInterval(_systemTagTimer); _systemTagTimer = null; }
  if (systemAudioQueue.length === 0) {
    systemPlaying = false;
    currentSystemAudio = null;
    window.clearSubtitle?.();
    if (systemTtsAllReceived) {
      systemTtsAllReceived = false;
      window.systemAudioEnded?.();
    }
    if (!isPlaying) {
      if (audioQueue.length > 0) {
        playNext();
      } else if (ttsAllReceived) {
        // The system message went in front of the last chunk of a description (playNext
        // handed over), so nothing else will end that description: do it now, or the
        // next screenshot is never scheduled.
        sendSpeechEnded();
      }
    }
    return;
  }
  // Never over a description chunk that is already playing: stay queued;
  // playNext hands over at the end of that chunk.
  if (isPlaying) return;
  systemPlaying = true;
  const { audio_url, timeline, tags, text, words } = systemAudioQueue.shift();
  _clearSubtitleTimer();
  window.setSubtitleChunk?.(words, text);
  const audio = new Audio(audio_url);
  audio.volume = volume;
  currentSystemAudio = audio;
  window.setSystemLipSyncData?.(timeline, audio);
  let sysTagIdx = 0;
  _systemTagTimer = setInterval(() => {
    if (!currentSystemAudio) return;
    const t = currentSystemAudio.currentTime;
    window.tickSubtitle?.(t);
    while (sysTagIdx < tags.length && tags[sysTagIdx].time <= t) {
      window.setEmotion?.(tags[sysTagIdx].name);
      sysTagIdx++;
    }
  }, 50);
  audio.addEventListener("ended", playNextSystemAudio);
  audio.addEventListener("error", playNextSystemAudio);
  audio.play().catch(playNextSystemAudio);
}

window.cancelSystemTts = function() {
  _systemTtsCancelled = true;
  systemAudioQueue = [];
  systemTtsAllReceived = false;
  if (_systemTagTimer !== null) { clearInterval(_systemTagTimer); _systemTagTimer = null; }
  if (currentSystemAudio) {
    currentSystemAudio.pause();
    currentSystemAudio.src = '';
    currentSystemAudio = null;
    // What the voice drove stops with it.
    window.setSystemLipSyncData?.([], null);
    window.setEmotion?.(null);
  }
  systemPlaying = false;
  window.clearSubtitle?.();
};

// `voiceTurn` is the number from a `voice_capture` event: the screenshot is that
// voice turn's, not the normal cycle's.
async function takeScreenshot(voiceTurn = null) {
  try {
    await invoke("take_screenshot", {
      monitorIdx: selectedMonitorIdx,
      clip: selectedClip,
      voiceTurn,
    });
  } catch (e) {
    console.error("[screenshot] take_screenshot failed:", e);
    setPhase(`Error: screenshot failed: ${e}`, "none");
  }
}

// --- Controls ---
function stopCycle() {
  if (!running) return;
  // Not started on the backend yet: waiting for the greeting, or for the first screenshot.
  const pendingStart = _startCycleTimer !== null || _awaitingGreeting;
  if (_startCycleTimer !== null) {
    clearTimeout(_startCycleTimer);
    _startCycleTimer = null;
  }
  _awaitingGreeting = false;
  _cycleStartPending = false;
  cancelScreenshotTimer();
  _voiceTurnActive = false;
  _heardText = null;
  _previewBackup = null;
  setRunning(false);
  resetAudio();
  window.clearSubtitle?.();
  _stopPending = true;
  startStopBtn.disabled = true;
  window.stopAvatar?.();
  setPhase("Idle", "none");
  if (!pendingStart) invoke("stop_cycle").catch(reportError);
}

startStopBtn.addEventListener("click", () => {
  if (running) {
    stopCycle();
  } else {
    setRunning(true);
    // With a greeting, the first screenshot waits until it has been said (onGreetingDone).
    const greetingFollows = window.startAvatar?.() === true && cfgGreetingPrompt.value.trim() !== "";
    currentFrameUrl = null;
    currentFrameEl.src = "";
    currentFrameEl.classList.add("hidden");
    prevFrameEl.src = "";
    prevFrameEl.classList.add("hidden");
    diffInfoEl.classList.add("hidden");
    _cycleStartPending = true;
    if (greetingFollows) {
      _awaitingGreeting = true;
      setPhase("Greeting…", "up");
    } else {
      startCycleAfterDelay();
    }
  }
});

// True from Play until the avatar has said its greeting, when the cycle starts.
let _awaitingGreeting = false;

window.onGreetingDone = function () {
  if (!_awaitingGreeting) return;
  _awaitingGreeting = false;
  if (running) startCycleAfterDelay();
};

// Starts the cycle on the backend and takes its first screenshot, after the delay.
function startCycleAfterDelay() {
  const delayMs = (currentConfig.pre_screenshot_delay ?? 2.0) * 1000;
  setPhase("Screenshot in", "down", delayMs);
  _startCycleTimer = setTimeout(() => {
    _startCycleTimer = null;
    if (!running) { _cycleStartPending = false; return; }
    invoke("start_cycle")
      .finally(() => { _cycleStartPending = false; })
      .then(takeScreenshot)
      .catch(reportError);
  }, delayMs);
}

toggleSubtitleBtn.addEventListener("click", () => {
  subtitlesVisible = !subtitlesVisible;
  toggleSubtitleBtn.classList.toggle("active", subtitlesVisible);
  window.setSubtitlesVisible?.(subtitlesVisible);
});

// --- Settings modal ---
settingsBtn.addEventListener("click", openModal);
modalCancel.addEventListener("click", closeModal);
// Close on a click on the backdrop only if the press started there too: a text
// selection dragged out of a field ends over the backdrop, and the browser
// then reports the click on the overlay.
let modalPressOnBackdrop = false;
modalOverlay.addEventListener("mousedown", (e) => { modalPressOnBackdrop = e.target === modalOverlay; });
modalOverlay.addEventListener("click", (e) => {
  if (e.target === modalOverlay && modalPressOnBackdrop) closeModal();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && pickerOverlay.classList.contains("hidden")) closeModal();
});

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b === btn));
    document.getElementById("tab-llm").classList.toggle("hidden", btn.dataset.tab !== "llm");
    document.getElementById("tab-capture").classList.toggle("hidden", btn.dataset.tab !== "capture");
    document.getElementById("tab-ui").classList.toggle("hidden", btn.dataset.tab !== "ui");
    document.getElementById("tab-voice").classList.toggle("hidden", btn.dataset.tab !== "voice");
    document.getElementById("tab-prompts").classList.toggle("hidden", btn.dataset.tab !== "prompts");
    // The microphone is only open for the level meter while its tab is showing.
    setVoiceMonitor(btn.dataset.tab === "voice");
  });
});

function openModal() {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === "llm"));
  document.getElementById("tab-llm").classList.remove("hidden");
  document.getElementById("tab-capture").classList.add("hidden");
  document.getElementById("tab-ui").classList.add("hidden");
  document.getElementById("tab-voice").classList.add("hidden");
  document.getElementById("tab-prompts").classList.add("hidden");
  populateModal();
  modalOverlay.classList.remove("hidden");
}

function closeModal() {
  setVoiceMonitor(false);
  stopHotkeyRecording();
  modalOverlay.classList.add("hidden");
  // Drop any live previews (e.g. subtitle vertical position) back to saved state.
  window.applySubtitleAppearance?.();
}

function populateModal() {
  vlmProviderSelect.value = currentConfig.vlm_provider || "gemini";
  vlmModelInput.value = currentConfig.vlm_model || (vlmCatalogue[vlmProviderSelect.value] ?? [])[0]?.name || "";
  vlmModelOverridesInput.value = currentConfig.vlm_model_overrides ?? "";
  vlmOverridesDetails.open = !!currentConfig.vlm_model_overrides;
  imageDetailSelect.value = currentConfig.image_detail ?? "model_default";
  updateImageDetailVisibility();

  ttsVoiceInput.value = currentConfig.tts_voice ?? "af_heart";

  volumeInput.value = volume;
  volumePctEl.textContent = Math.round(volume * 100) + "%";

  preScreenshotInput.value   = currentConfig.pre_screenshot_delay ?? 2.0;
  diffThreshInput.value   = currentConfig.difference_threshold ?? 0.0;
  diffMeasureSelect.value = currentConfig.difference_measure ?? "mse";
  maxHistoryInput.value   = currentConfig.max_history_size ?? 0;
  geminiKeyInput.value       = "";
  openaiKeyInput.value       = "";
  openaiBaseUrlInput.value        = currentConfig.openai_base_url ?? "";
  openaiCompatKeyInput.value       = "";
  openaiCompatKeyInput.placeholder = currentConfig.openai_compat_api_key ? "unchanged" : "";
  cfgSubtitleMode.checked = subtitleMode === "separated";
  cfgPromptset.value = currentPromptsetName;
  _updatePromptsetBtns();
  cfgAvatarModel.value = currentConfig.active_model ?? "default";
  cfgIdleToDance.value = currentConfig.idle_to_dance_secs ?? 180;
  populateVoice();
  invoke("avatar_models")
    .then(names => { avatarModelNames = _toModelCandidates(names); })
    .catch(() => {});
  invoke("gpu_status").then(showGpuStatus).catch(() => {
    document.getElementById("gpu-status").textContent = "";
    cudaRow.classList.add("hidden");
  });
  cfgBgColor.value = bgColor;
  cfgBgPreview.style.background = bgColor;
  cfgFgColor.value = fgColor;
  cfgFgPreview.style.background = fgColor;

  const vpos = localStorage.getItem("lpc_subtitle_vpos") ?? "100";
  cfgSubtitleVpos.value = vpos;
  cfgSubtitleVposNum.value = vpos;
  cfgSubtitleFont.value = localStorage.getItem("lpc_subtitle_font_px") ?? "17";
  cfgSubtitleLines.value = localStorage.getItem("lpc_subtitle_lines") ?? "2";
  cfgAutoplay.checked = autoplay;
  cfgHighlightEnabled.checked = (localStorage.getItem("lpc_highlight_enabled") ?? "1") === "1";
  const hlColor = localStorage.getItem("lpc_highlight_color") ?? "#4a9eff";
  cfgHlColor.value = hlColor;
  cfgHlPreview.style.background = hlColor;

  // Monitor dropdown — populate async, don't block the modal opening
  cfgMonitorSelect.innerHTML = `<option value="${selectedMonitorIdx}">Loading…</option>`;
  invoke("list_monitors").then(monitors => {
    cfgMonitorSelect.innerHTML = monitors.map((m, i) =>
      `<option value="${i}">${m.name} (${m.width}×${m.height})${m.is_primary ? " ✓" : ""}</option>`
    ).join("");
    cfgMonitorSelect.value = String(selectedMonitorIdx);
  }).catch(() => {
    cfgMonitorSelect.innerHTML = '<option value="0">Monitor 0</option>';
    cfgMonitorSelect.value = "0";
  });

  // Clip region
  if (selectedClip) {
    [cfgClipX.value, cfgClipY.value, cfgClipW.value, cfgClipH.value] = selectedClip;
  } else {
    cfgClipX.value = cfgClipY.value = cfgClipW.value = cfgClipH.value = "";
  }
}

// The "GPU acceleration" section of the LLM tab. CUDA is offered only with an
// NVIDIA card and a build that can download it; users who don't want it are
// never asked.
const cudaRow  = document.getElementById("cuda-row");
const cudaHint = document.getElementById("cuda-hint");
const cudaBtn  = document.getElementById("cuda-btn");
let cudaAction = null;

function showGpuStatus(status) {
  document.getElementById("gpu-status").textContent = status.gpu
    ? `Local models run on the GPU: ${status.gpu} (${status.backend}).`
    : "Local models run on the CPU, which is slow (tens of seconds per screenshot). No usable GPU was found.";
  const offered = status.nvidia_gpu
    && (status.cuda_downloadable || status.cuda_installed || status.cuda_removal_pending);
  cudaRow.classList.toggle("hidden", !offered);
  cudaBtn.disabled = false;
  if (status.cuda_removal_pending) {
    cudaHint.textContent = status.backend === "CUDA"
      ? "CUDA will be removed the next time the app starts. Until then it is still loaded and in use, so restart the app to switch to another backend."
      : "CUDA will be removed the next time the app starts.";
    cudaBtn.classList.add("hidden");
  } else if (status.cuda_installed) {
    cudaHint.textContent = status.backend === "CUDA"
      ? "CUDA is installed and in use."
      : "CUDA is installed, but it could not be loaded (is the NVIDIA driver recent enough?).";
    cudaBtn.textContent = "Remove CUDA";
    cudaBtn.classList.remove("hidden");
    cudaAction = "remove_cuda_backend";
  } else {
    cudaHint.textContent = `CUDA can make local models somewhat faster on your NVIDIA card (about 1.3× in our tests; Vulkan already gets most of the way). Download: about ${status.cuda_size_mb} MB, including NVIDIA's cuBLAS libraries, which come with NVIDIA's licence.`;
    cudaBtn.textContent = "Install CUDA";
    cudaBtn.classList.remove("hidden");
    cudaAction = "download_cuda_backend";
  }
}

cudaBtn.addEventListener("click", () => {
  cudaBtn.disabled = true;
  if (cudaAction === "download_cuda_backend") cudaHint.textContent = "Downloading the CUDA backend…";
  invoke(cudaAction).then(showGpuStatus).catch(error => {
    reportError(error);
    invoke("gpu_status").then(showGpuStatus).catch(() => {});
  });
});

// Image detail only means something to a local model.
function updateImageDetailVisibility() {
  imageDetailRow.classList.toggle("hidden", vlmProviderSelect.value !== "local");
}

vlmProviderSelect.addEventListener("change", () => {
  updateImageDetailVisibility();
  vlmModelInput.value              = (vlmCatalogue[vlmProviderSelect.value] ?? [])[0]?.name ?? "";
  vlmModelOverridesInput.value     = "";
  vlmOverridesDetails.open         = false;
  openaiBaseUrlInput.value         = "";
  openaiCompatKeyInput.value       = "";
  openaiCompatKeyInput.placeholder = "";
});

function _onVlmModelSelected(entry) {
  const overrides = {};
  for (const k of ["processor_kwargs", "model_kwargs", "generation_kwargs"]) {
    const v = entry[k];
    if (v && Object.keys(v).length > 0) overrides[k] = v;
  }
  if (entry.response_re) overrides.response_re = entry.response_re;
  vlmModelOverridesInput.value = Object.keys(overrides).length
    ? JSON.stringify(overrides, null, 2)
    : "";
  openaiBaseUrlInput.value        = entry.base_url ?? "";
  openaiCompatKeyInput.value       = "";
  openaiCompatKeyInput.placeholder = "";
}

// A combobox that filters its list while typing, shows the full list on focus,
// and snaps to the top filtered match on blur/Tab unless the user picked an
// item from the list explicitly (picking a shorter candidate that is itself a
// substring of a later one, e.g. "gpt-4o" vs "gpt-4o-mini", would otherwise get
// silently overwritten by the substring match on blur).
function _initCombo(inputEl, dropdownEl, wrapperEl, getCandidates, onSelect = null) {
  let explicitlySelected = false;

  function norm(c) {
    return typeof c === "string" ? { name: c, display_name: c } : c;
  }

  function filteredCandidates() {
    const typed = inputEl.value.trim().toLowerCase();
    const all = getCandidates().map(norm);
    return typed ? all.filter((c) =>
      c.name.toLowerCase().includes(typed) ||
      c.display_name.toLowerCase().includes(typed)
    ) : all;
  }

  function render(candidates) {
    dropdownEl.innerHTML = "";
    for (const candidate of candidates) {
      const li = document.createElement("li");
      li.textContent = candidate.display_name;
      if (candidate.name === inputEl.value) li.classList.add("combo-selected");
      li.addEventListener("mousedown", (e) => {
        e.preventDefault(); // keep focus on input
        inputEl.value = candidate.name;
        explicitlySelected = true;
        dropdownEl.classList.add("hidden");
        onSelect?.(candidate);
      });
      dropdownEl.appendChild(li);
    }
    dropdownEl.classList.toggle("hidden", candidates.length === 0);
  }

  inputEl.addEventListener("focus", () => render(getCandidates().map(norm)));

  inputEl.addEventListener("input", () => {
    explicitlySelected = false;
    render(filteredCandidates());
  });

  inputEl.addEventListener("blur", () => {
    if (!explicitlySelected) {
      const candidates = filteredCandidates();
      if (candidates.length > 0) inputEl.value = candidates[0].name;
    }
    dropdownEl.classList.add("hidden");
  });

  document.addEventListener("mousedown", (e) => {
    if (!wrapperEl.contains(e.target)) dropdownEl.classList.add("hidden");
  });
}

_initCombo(vlmModelInput, vlmModelDropdown, vlmModelCombo, () => vlmCatalogue[vlmProviderSelect.value] ?? [], _onVlmModelSelected);
_initCombo(ttsVoiceInput, ttsVoiceDropdown, ttsVoiceCombo, () => ttsVoices);
_initCombo(cfgAvatarModel, avatarModelDropdown, document.getElementById("avatar-model-combo"), () => avatarModelNames);

avatarModelComboBtn.addEventListener("mousedown", (e) => {
  e.preventDefault(); // keep focus on input
  if (avatarModelDropdown.classList.contains("hidden")) {
    cfgAvatarModel.focus();
  } else {
    cfgAvatarModel.blur();
  }
});

openModelFolderBtn.addEventListener("click", () => {
  invoke("open_model_dir").catch(reportError);
});

function setVolume(v, save = false) {
  volume = v;
  barVolumeInput.value = v;
  volumeInput.value = v;
  volumePctEl.textContent = Math.round(v * 100) + "%";
  barMuteBtn.textContent = v <= 0 ? "🔇" : "🔊";
  if (currentAudio) currentAudio.volume = v;
  if (save) localStorage.setItem("lpc_volume", v);
}

volumeInput.addEventListener("input", () => {
  preMuteVolume = null;
  setVolume(parseFloat(volumeInput.value));
});

barVolumeInput.addEventListener("input", () => {
  preMuteVolume = null;
  setVolume(parseFloat(barVolumeInput.value));
});

barMuteBtn.addEventListener("click", () => {
  if (preMuteVolume !== null) {
    const v = preMuteVolume;
    preMuteVolume = null;
    setVolume(v);
  } else if (volume > 0) {
    preMuteVolume = volume;
    setVolume(0);
  }
});

// Prevent focus shift on mousedown so blur doesn't fire before the click
// handler reads input values (especially the avatar model combo).
modalOk.addEventListener("mousedown", (e) => e.preventDefault());

modalOk.addEventListener("click", () => {
  const overridesRaw = vlmModelOverridesInput.value.trim();
  if (overridesRaw) {
    try { JSON.parse(overridesRaw); } catch {
      alert("Model overrides: invalid JSON");
      return;
    }
  }

  const updates = {
    vlm_provider: vlmProviderSelect.value || "gemini",
    vlm_model: vlmModelInput.value.trim() || null,
    vlm_model_overrides: overridesRaw || null,
    image_detail: imageDetailSelect.value || "model_default",
    tts_voice: ttsVoiceInput.value.trim() || "af_heart",
    active_model: cfgAvatarModel.value.trim() || "default",
    idle_to_dance_secs: parseInt(cfgIdleToDance.value, 10) || 180,
    pre_screenshot_delay: parseFloat(preScreenshotInput.value) || 2.0,
    difference_threshold: parseFloat(diffThreshInput.value) || 0.0,
    difference_measure: diffMeasureSelect.value || "mse",
    max_history_size: parseInt(maxHistoryInput.value, 10) || 0,
  };
  Object.assign(updates, {
    voice_activation: cfgVoiceActivation.value,
    voice_hotkey: cfgVoiceHotkey.value.trim() || null,
    voice_input_end: cfgVoiceEnd.value,
    voice_input_device: cfgVoiceDevice.value || null,
    voice_language: cfgVoiceLanguage.value.trim() || "auto",
    voice_capture_moment: cfgVoiceCapture.value,
    voice_model: cfgVoiceModel.value || "base",
    voice_use_gpu: cfgVoiceUseGpu.value,
    voice_threshold_db: parseFloat(cfgVoiceThreshold.value),
    voice_barge_in: cfgVoiceBargeIn.checked,
  });
  if (geminiKeyInput.value) updates.gemini_api_key = geminiKeyInput.value;
  if (openaiKeyInput.value) updates.openai_api_key = openaiKeyInput.value;
  updates.openai_base_url = openaiBaseUrlInput.value.trim() || null;
  if (openaiCompatKeyInput.value) updates.openai_compat_api_key = openaiCompatKeyInput.value;

  // Changing the VLM or TTS model tears down and rebuilds it on the backend,
  // so a running cycle would hit a "no model configured" error mid-flight.
  // Stop first (full UI reset included) so the change lands on an idle app.
  const modelChanged =
    updates.vlm_provider !== currentConfig.vlm_provider ||
    updates.vlm_model !== currentConfig.vlm_model ||
    updates.vlm_model_overrides !== currentConfig.vlm_model_overrides ||
    (updates.vlm_provider === "local" && updates.image_detail !== currentConfig.image_detail) ||
    updates.tts_voice !== currentConfig.tts_voice;
  if (modelChanged) stopCycle();

  setVolume(parseFloat(volumeInput.value), true);

  const newMode = cfgSubtitleMode.checked ? "separated" : "overlay";
  if (newMode !== subtitleMode) {
    applySubtitleMode(newMode);
    localStorage.setItem("lpc_subtitle_mode", newMode);
  }

  const newBg = _normalizeHex(cfgBgColor.value);
  const newFg = _normalizeHex(cfgFgColor.value);
  if (isValidHex(newBg) && isValidHex(newFg)) {
    applyColors(newBg, newFg);
    localStorage.setItem("lpc_bg_color", newBg);
    localStorage.setItem("lpc_fg_color", newFg);
  }

  const sVpos = parseInt(cfgSubtitleVposNum.value, 10);
  localStorage.setItem("lpc_subtitle_vpos", String(Number.isFinite(sVpos) ? Math.min(100, Math.max(0, sVpos)) : 100));
  const sFont = parseInt(cfgSubtitleFont.value, 10);
  localStorage.setItem("lpc_subtitle_font_px", String(Number.isFinite(sFont) && sFont >= 8 ? sFont : 17));
  const sLines = parseInt(cfgSubtitleLines.value, 10);
  localStorage.setItem("lpc_subtitle_lines", String(Number.isFinite(sLines) && sLines >= 0 ? sLines : 2));
  autoplay = cfgAutoplay.checked;
  localStorage.setItem("lpc_autoplay", autoplay ? "1" : "0");
  localStorage.setItem("lpc_highlight_enabled", cfgHighlightEnabled.checked ? "1" : "0");
  const newHl = _normalizeHex(cfgHlColor.value);
  if (isValidHex(newHl)) localStorage.setItem("lpc_highlight_color", newHl);
  window.applySubtitleAppearance?.();

  // Monitor and clip region
  const newMonitorIdx = parseInt(cfgMonitorSelect.value, 10);
  const cx = parseInt(cfgClipX.value, 10);
  const cy = parseInt(cfgClipY.value, 10);
  const cw = parseInt(cfgClipW.value, 10);
  const ch = parseInt(cfgClipH.value, 10);
  selectedMonitorIdx = isNaN(newMonitorIdx) ? 0 : newMonitorIdx;
  selectedClip = (!isNaN(cx) && !isNaN(cy) && cw > 0 && ch > 0) ? [cx, cy, cw, ch] : null;
  localStorage.setItem("lpc_monitor", String(selectedMonitorIdx));
  localStorage.setItem("lpc_clip", selectedClip ? JSON.stringify(selectedClip) : "");

  const configSaved = invoke("set_config", { data: updates, persist: true }).catch(reportError);
  window.setIdleToDanceSecs?.(updates.idle_to_dance_secs);

  // Apply the prompt fields exactly as shown, whether or not they were saved as
  // a named promptset. Session-only — a Save persists them, a restart reverts.
  // After set_config (a change of avatar model resets the pre-generated
  // messages there, and this must come after that), and before the reload
  // below, which would otherwise throw the edited fields away.
  const promptsApplied = configSaved.then(() => invoke("apply_prompts", {
    fields: {
      system_prompt:   cfgSystemPrompt.value,
      prompt:          cfgPromptText.value,
      first_prompt:    cfgFirstPrompt.value,
      history_prompt:  cfgHistoryPrompt.value,
      compact_prompt:  cfgCompactPrompt.value,
      voice_prompt:    cfgVoicePrompt.value,
      greeting_prompt: cfgGreetingPrompt.value,
      farewell_prompt: cfgFarewellPrompt.value,
      lonely_prompt:   cfgLonelyPrompt.value,
      acknowledgements: cfgAcknowledgements.value,   // one per line; the backend splits it
    },
  })).catch(reportError);

  const avatarModelChanged = updates.active_model !== (currentConfig.active_model ?? "default");
  if (avatarModelChanged) {
    closeModal();
    setPhase("Reloading for model change…", "up");
    promptsApplied.then(() => setTimeout(() => location.reload(), 500));
    return;
  }
  closeModal();
});

// --- Promptset combobox ---
function _openPromptsetDropdown() {
  const current = cfgPromptset.value.trim();
  promptsetDropdown.innerHTML = "";
  for (const name of promptsetNames) {
    const li = document.createElement("li");
    li.textContent = name;
    if (name === current) li.classList.add("combo-selected");
    li.addEventListener("mousedown", (e) => {
      e.preventDefault(); // keep focus on input
      cfgPromptset.value = name;
      _closePromptsetDropdown();
      _updatePromptsetBtns();
    });
    promptsetDropdown.appendChild(li);
  }
  promptsetDropdown.classList.remove("hidden");
}

function _closePromptsetDropdown() {
  promptsetDropdown.classList.add("hidden");
}

promptsetComboBtn.addEventListener("click", () => {
  if (promptsetDropdown.classList.contains("hidden")) {
    _openPromptsetDropdown();
    cfgPromptset.focus();
  } else {
    _closePromptsetDropdown();
  }
});

document.addEventListener("mousedown", (e) => {
  if (!e.target.closest("#promptset-combo")) _closePromptsetDropdown();
});

function _updatePromptsetBtns() {
  const isDefault = cfgPromptset.value.trim() === "default";
  promptsetSave.disabled   = isDefault;
  promptsetDelete.disabled = isDefault;
}

cfgPromptset.addEventListener("input", _updatePromptsetBtns);

promptsetLoad.addEventListener("click", () => {
  const name = cfgPromptset.value.trim() || "default";
  invoke("load_promptset", { name })
    .then(r => handleMessage({ type: "promptset_loaded", ...r }))
    .catch(reportError);
});

promptsetSave.addEventListener("click", () => {
  const name = cfgPromptset.value.trim();
  if (!name || name === "default") return;
  invoke("save_promptset", {
    name,
    fields: {
      system_prompt:   cfgSystemPrompt.value,
      prompt:          cfgPromptText.value,
      first_prompt:    cfgFirstPrompt.value,
      history_prompt:  cfgHistoryPrompt.value,
      compact_prompt:  cfgCompactPrompt.value,
      voice_prompt:    cfgVoicePrompt.value,
      greeting_prompt: cfgGreetingPrompt.value,
      farewell_prompt: cfgFarewellPrompt.value,
      lonely_prompt:   cfgLonelyPrompt.value,
      acknowledgements: cfgAcknowledgements.value.split("\n").map(l => l.trim()).filter(Boolean),
    },
  })
    .then(names => handleMessage({ type: "promptsets", names }))
    .catch(reportError);
});

promptsetDelete.addEventListener("click", () => {
  const name = cfgPromptset.value.trim();
  if (!name || name === "default") return;
  invoke("delete_promptset", { name })
    .then(r => handleMessage({ type: "promptset_loaded", ...r }))
    .catch(reportError);
});

// --- Voice tab ---

// Which parts of the tab apply to the chosen way of starting a turn.
function updateVoiceVisibility() {
  const mode = cfgVoiceActivation.value;
  voicePttSettings.classList.toggle("hidden", mode !== "push_to_talk");
  voiceThresholdSettings.classList.toggle("hidden", mode !== "threshold");
  voiceMeter.classList.toggle("no-threshold", mode !== "threshold");
}

function showVoiceThreshold() {
  const db = parseFloat(cfgVoiceThreshold.value);
  cfgVoiceThresholdDb.textContent = `${db} dB`;
  voiceMeterMark.style.left = `${meterPercent(db)}%`;
}

// The meter runs from -80 dB (silence) to 0 dB (the loudest there is).
function meterPercent(db) {
  return Math.min(100, Math.max(0, ((db + 80) / 80) * 100));
}

function updateVoiceMeter(db) {
  voiceMeterFill.style.width = `${meterPercent(db)}%`;
  const threshold = parseFloat(cfgVoiceThreshold.value);
  voiceMeter.classList.toggle("above", cfgVoiceActivation.value === "threshold" && db >= threshold);
}

// Asks the backend for the microphone's level (for the meter) or stops asking.
let _voiceMonitor = false;
function setVoiceMonitor(on) {
  if (on === _voiceMonitor) return;
  _voiceMonitor = on;
  invoke("voice_monitor", { on }).catch(reportError);
  if (!on) updateVoiceMeter(-120);
}

function populateVoice() {
  cfgVoiceActivation.value = currentConfig.voice_activation ?? "off";
  cfgVoiceHotkey.value = currentConfig.voice_hotkey ?? "";
  cfgVoiceEnd.value = currentConfig.voice_input_end ?? "release";
  cfgVoiceLanguage.value = currentConfig.voice_language ?? "auto";
  cfgVoiceCapture.value = currentConfig.voice_capture_moment ?? "start";
  cfgVoiceUseGpu.value = currentConfig.voice_use_gpu ?? "auto";
  cfgVoiceThreshold.value = currentConfig.voice_threshold_db ?? -45;
  cfgVoiceBargeIn.checked = !!currentConfig.voice_barge_in;
  updateVoiceVisibility();
  showVoiceThreshold();
  updateVoiceMeter(-120);

  const savedDevice = currentConfig.voice_input_device ?? "";
  cfgVoiceDevice.innerHTML = '<option value="">System default</option>';
  invoke("list_input_devices").then(devices => {
    for (const d of devices) {
      const option = document.createElement("option");
      option.value = d.id;
      option.textContent = d.name + (d.is_default ? " (default)" : "");
      cfgVoiceDevice.appendChild(option);
    }
    if (savedDevice && !devices.some(d => d.id === savedDevice)) {
      const option = document.createElement("option");
      option.value = savedDevice;
      option.textContent = `${savedDevice} (not connected)`;
      cfgVoiceDevice.appendChild(option);
    }
    cfgVoiceDevice.value = savedDevice;
  }).catch(() => {});

  const savedModel = currentConfig.voice_model ?? "base";
  invoke("asr_models").then(models => {
    cfgVoiceModel.innerHTML = "";
    for (const m of models) {
      const option = document.createElement("option");
      option.value = m.name;
      option.textContent = m.label;
      cfgVoiceModel.appendChild(option);
    }
    cfgVoiceModel.value = savedModel;
  }).catch(() => {});

  voiceAsrStatus.textContent = "";
  invoke("asr_status").then(status => {
    voiceAsrStatus.textContent = status
      ? `Speech recognition runs on the ${status.device}: ${status.detail}.`
      : (currentConfig.voice_activation ?? "off") === "off" ? "" : "Speech recognition is not loaded.";
  }).catch(() => {});
}

cfgVoiceActivation.addEventListener("change", () => { updateVoiceVisibility(); updateVoiceMeter(-120); });
cfgVoiceThreshold.addEventListener("input", showVoiceThreshold);

// Hotkey: "Record" waits for the next key combination and writes it the way the
// backend's shortcut parser reads it ("Ctrl+Shift+KeyV", "F9", "Alt+Space").
let _hotkeyListener = null;
const _MODIFIER_CODES = new Set(["ControlLeft", "ControlRight", "ShiftLeft", "ShiftRight", "AltLeft", "AltRight", "MetaLeft", "MetaRight"]);

function stopHotkeyRecording() {
  if (!_hotkeyListener) return;
  window.removeEventListener("keydown", _hotkeyListener, true);
  _hotkeyListener = null;
  voiceHotkeyRecord.textContent = "Record";
}

voiceHotkeyRecord.addEventListener("click", () => {
  if (_hotkeyListener) { stopHotkeyRecording(); return; }
  voiceHotkeyRecord.textContent = "Press the keys…";
  _hotkeyListener = (e) => {
    // Nothing else may react to these keys meanwhile (Escape would close the settings).
    e.preventDefault();
    e.stopImmediatePropagation();
    if (e.code === "Escape") { stopHotkeyRecording(); return; }
    if (_MODIFIER_CODES.has(e.code)) return;   // wait for the key itself
    const parts = [];
    if (e.ctrlKey) parts.push("Ctrl");
    if (e.altKey) parts.push("Alt");
    if (e.shiftKey) parts.push("Shift");
    if (e.metaKey) parts.push("Super");
    parts.push(e.code);
    cfgVoiceHotkey.value = parts.join("+");
    stopHotkeyRecording();
  };
  window.addEventListener("keydown", _hotkeyListener, true);
});

voiceHotkeyClear.addEventListener("click", () => { stopHotkeyRecording(); cfgVoiceHotkey.value = ""; });

// Tells the backend whether the avatar is speaking, so that voice input does not take
// its voice for the user's. Polled, because audio starts and ends in many places.
let _lastSpeaking = false;
setInterval(() => {
  const speaking = isPlaying || systemPlaying;
  if (speaking === _lastSpeaking) return;
  _lastSpeaking = speaking;
  invoke("voice_set_speaking", { speaking }).catch(() => {});
}, 100);

// Fetch model config and init avatar. Guarded to run only once.
let _avatarInitStarted = false;
async function initAvatarOnce() {
  if (_avatarInitStarted) return;
  _avatarInitStarted = true;
  const modelCfg = await invoke("model_config").catch(() => ({}));
  window.initLipSync?.(modelCfg);
  window.initAvatar?.(modelCfg);
  const _SYSTEM_MSG_NAMES = new Set(['greeting', 'farewell', 'lonely']);
  window.onAvatarHidden = function () { _stopPending = false; checkReady(); };
  window.setSynthesisCallback?.((payload) => {
    _systemTtsCancelled = false;
    const call = _SYSTEM_MSG_NAMES.has(payload)
      ? invoke("play_system_message", { name: payload })
      : invoke("synthesize", { text: payload });
    call.catch(() => window.systemAudioEnded?.());
  });
}

// Wait for "load": the avatar module (imports from a CDN) only defines
// window.initAvatar and friends once it has run, which "load" waits for.
window.addEventListener("load", connectBackend);

// --- Appearance colors ---
function isValidHex(s) { return /^#[0-9a-fA-F]{6}$/.test(s); }

function applyColors(bg, fg) {
  bgColor = bg;
  fgColor = fg;
  document.documentElement.style.setProperty("--lpc-bg", bg);
  document.documentElement.style.setProperty("--lpc-fg", fg);
}

applyColors(bgColor, fgColor);

function _normalizeHex(s) {
  s = s.trim();
  if (/^[0-9a-fA-F]{6}$/.test(s)) s = "#" + s;
  return s;
}

cfgBgColor.addEventListener("input", () => {
  const v = _normalizeHex(cfgBgColor.value);
  if (isValidHex(v)) cfgBgPreview.style.background = v;
});
cfgFgColor.addEventListener("input", () => {
  const v = _normalizeHex(cfgFgColor.value);
  if (isValidHex(v)) cfgFgPreview.style.background = v;
});
cfgHlColor.addEventListener("input", () => {
  const v = _normalizeHex(cfgHlColor.value);
  if (isValidHex(v)) cfgHlPreview.style.background = v;
});

// Subtitle vertical position — slider and number box mirror each other, with a
// live preview while the modal is open (reverted on Cancel via closeModal).
function _syncVpos(v) {
  const n = Math.min(100, Math.max(0, parseInt(v, 10) || 0));
  cfgSubtitleVpos.value = String(n);
  cfgSubtitleVposNum.value = String(n);
  window.setSubtitleVpos?.(n);
}
cfgSubtitleVpos.addEventListener("input", () => _syncVpos(cfgSubtitleVpos.value));
cfgSubtitleVposNum.addEventListener("input", () => _syncVpos(cfgSubtitleVposNum.value));

// --- Capture section handlers ---
cfgMonitorSelect.addEventListener("change", () => {
  cfgClipX.value = cfgClipY.value = cfgClipW.value = cfgClipH.value = "";
});

cfgClearClipBtn.addEventListener("click", () => {
  cfgClipX.value = cfgClipY.value = cfgClipW.value = cfgClipH.value = "";
});

cfgPickRegionBtn.addEventListener("click", openPicker);

// --- Region picker ---
let _pickerImg = null;
let _pickerZoom = 1.0;       // 1.0 = fit to canvas
let _pickerPan = { x: 0, y: 0 };
let _pickerFitScale = 1.0;
let _pickerSel = null;       // { x, y, w, h } in image pixels
let _pickerDrag = null;      // { type: 'select'|'pan'|'resize'|'move', ... }
let _pickerSpaceDown = false;
let _pickerCtx = null;
let _pickerCaptureTimeout = null;
let _pickerCountInterval = null;

function _pickerToImg(cx, cy) {
  if (!_pickerImg) return { x: 0, y: 0 };
  const scale = _pickerZoom * _pickerFitScale;
  const ox = (pickerCanvas.width - _pickerImg.naturalWidth * scale) / 2 + _pickerPan.x;
  const oy = (pickerCanvas.height - _pickerImg.naturalHeight * scale) / 2 + _pickerPan.y;
  return { x: (cx - ox) / scale, y: (cy - oy) / scale };
}

function _pickerDraw() {
  if (!_pickerCtx || !_pickerImg) return;
  const ctx = _pickerCtx;
  const cw = pickerCanvas.width;
  const ch = pickerCanvas.height;
  const iw = _pickerImg.naturalWidth;
  const ih = _pickerImg.naturalHeight;
  const scale = _pickerZoom * _pickerFitScale;
  const ox = (cw - iw * scale) / 2 + _pickerPan.x;
  const oy = (ch - ih * scale) / 2 + _pickerPan.y;

  ctx.clearRect(0, 0, cw, ch);
  ctx.drawImage(_pickerImg, ox, oy, iw * scale, ih * scale);

  if (_pickerSel && _pickerSel.w > 0 && _pickerSel.h > 0) {
    const sx = ox + _pickerSel.x * scale;
    const sy = oy + _pickerSel.y * scale;
    const sw = _pickerSel.w * scale;
    const sh = _pickerSel.h * scale;
    const ir = ox + iw * scale;
    const ib = oy + ih * scale;

    ctx.fillStyle = "rgba(0,0,0,0.55)";
    if (sy > oy)      ctx.fillRect(ox, oy, iw * scale, sy - oy);
    if (sy + sh < ib) ctx.fillRect(ox, sy + sh, iw * scale, ib - (sy + sh));
    if (sx > ox)      ctx.fillRect(ox, sy, sx - ox, sh);
    if (sx + sw < ir) ctx.fillRect(sx + sw, sy, ir - (sx + sw), sh);

    ctx.strokeStyle = "#4a9eff";
    ctx.lineWidth = 2;
    ctx.strokeRect(sx, sy, sw, sh);

    const hs = 8;
    ctx.fillStyle = "#4a9eff";
    for (const [hx, hy] of [[sx, sy], [sx + sw, sy], [sx, sy + sh], [sx + sw, sy + sh]]) {
      ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
    }
  }
}

function _pickerSyncInputs() {
  if (_pickerSel) {
    piX.value = _pickerSel.x; piY.value = _pickerSel.y;
    piW.value = _pickerSel.w; piH.value = _pickerSel.h;
  } else {
    piX.value = piY.value = piW.value = piH.value = "";
  }
}

function _pickerSyncSelFromInputs() {
  if (!_pickerImg) return;
  const x = parseInt(piX.value, 10), y = parseInt(piY.value, 10);
  const w = parseInt(piW.value, 10), h = parseInt(piH.value, 10);
  if (!isNaN(x) && !isNaN(y) && w > 0 && h > 0) {
    const iw = _pickerImg.naturalWidth, ih = _pickerImg.naturalHeight;
    _pickerSel = {
      x: Math.max(0, Math.min(iw - 1, x)),
      y: Math.max(0, Math.min(ih - 1, y)),
      w: Math.min(iw - Math.max(0, x), w),
      h: Math.min(ih - Math.max(0, y), h),
    };
  } else {
    _pickerSel = null;
  }
  _pickerDraw();
}

[piX, piY, piW, piH].forEach(el => el.addEventListener("input", _pickerSyncSelFromInputs));

function _pickerGetHandle(cx, cy) {
  if (!_pickerSel || _pickerSel.w <= 0 || _pickerSel.h <= 0 || !_pickerImg) return null;
  const scale = _pickerZoom * _pickerFitScale;
  const iw = _pickerImg.naturalWidth, ih = _pickerImg.naturalHeight;
  const ox = (pickerCanvas.width - iw * scale) / 2 + _pickerPan.x;
  const oy = (pickerCanvas.height - ih * scale) / 2 + _pickerPan.y;
  const sx = ox + _pickerSel.x * scale, sy = oy + _pickerSel.y * scale;
  const sw = _pickerSel.w * scale, sh = _pickerSel.h * scale;
  const hs = 10;
  for (const [hx, hy, corner, cursor] of [
    [sx,      sy,      "tl", "nw-resize"],
    [sx + sw, sy,      "tr", "ne-resize"],
    [sx,      sy + sh, "bl", "sw-resize"],
    [sx + sw, sy + sh, "br", "se-resize"],
  ]) {
    if (Math.abs(cx - hx) <= hs && Math.abs(cy - hy) <= hs) return { corner, cursor };
  }
  return null;
}

function _pickerIsInsideSel(cx, cy) {
  if (!_pickerSel || _pickerSel.w <= 0 || _pickerSel.h <= 0 || !_pickerImg) return false;
  const scale = _pickerZoom * _pickerFitScale;
  const iw = _pickerImg.naturalWidth, ih = _pickerImg.naturalHeight;
  const ox = (pickerCanvas.width - iw * scale) / 2 + _pickerPan.x;
  const oy = (pickerCanvas.height - ih * scale) / 2 + _pickerPan.y;
  const sx = ox + _pickerSel.x * scale, sy = oy + _pickerSel.y * scale;
  return cx >= sx && cx <= sx + _pickerSel.w * scale && cy >= sy && cy <= sy + _pickerSel.h * scale;
}

function _pickerUpdateCursor(cx, cy) {
  if (_pickerSpaceDown) return;
  const handle = _pickerGetHandle(cx, cy);
  if (handle) pickerCanvasWrap.style.cursor = handle.cursor;
  else if (_pickerIsInsideSel(cx, cy)) pickerCanvasWrap.style.cursor = "move";
  else pickerCanvasWrap.style.cursor = "crosshair";
}

pickerCanvas.addEventListener("mousedown", (e) => {
  e.preventDefault();
  const rect = pickerCanvas.getBoundingClientRect();
  const cx = e.clientX - rect.left, cy = e.clientY - rect.top;
  if (e.button === 1 || _pickerSpaceDown) {
    _pickerDrag = { type: "pan", startCx: cx, startCy: cy, panStart: { ..._pickerPan } };
    pickerCanvasWrap.style.cursor = "grabbing";
  } else if (e.button === 0) {
    const handle = _pickerGetHandle(cx, cy);
    if (handle) {
      const sel = _pickerSel;
      const anchorX = (handle.corner === "tl" || handle.corner === "bl") ? sel.x + sel.w : sel.x;
      const anchorY = (handle.corner === "tl" || handle.corner === "tr") ? sel.y + sel.h : sel.y;
      _pickerDrag = { type: "resize", anchor: { x: anchorX, y: anchorY } };
      pickerCanvasWrap.style.cursor = handle.cursor;
    } else if (_pickerIsInsideSel(cx, cy)) {
      _pickerDrag = { type: "move", imgStart: _pickerToImg(cx, cy), selStart: { ..._pickerSel } };
      pickerCanvasWrap.style.cursor = "move";
    } else {
      _pickerDrag = { type: "select", imgStart: _pickerToImg(cx, cy) };
      _pickerSel = null;
      _pickerSyncInputs();
      _pickerDraw();
    }
  }
});

pickerCanvas.addEventListener("mousemove", (e) => {
  const rect = pickerCanvas.getBoundingClientRect();
  const cx = e.clientX - rect.left, cy = e.clientY - rect.top;
  const imgPos = _pickerToImg(cx, cy);

  if (_pickerImg) {
    const ix = Math.max(0, Math.min(_pickerImg.naturalWidth - 1, Math.round(imgPos.x)));
    const iy = Math.max(0, Math.min(_pickerImg.naturalHeight - 1, Math.round(imgPos.y)));
    pickerCursorPos.textContent = `${ix}, ${iy}`;
  }

  if (!_pickerDrag) {
    _pickerUpdateCursor(cx, cy);
    return;
  }

  if (_pickerDrag.type === "pan") {
    _pickerPan.x = _pickerDrag.panStart.x + (cx - _pickerDrag.startCx);
    _pickerPan.y = _pickerDrag.panStart.y + (cy - _pickerDrag.startCy);
  } else if (_pickerImg) {
    const iw = _pickerImg.naturalWidth, ih = _pickerImg.naturalHeight;
    if (_pickerDrag.type === "select" || _pickerDrag.type === "resize") {
      const anchor = _pickerDrag.type === "resize" ? _pickerDrag.anchor : _pickerDrag.imgStart;
      const ax = Math.max(0, Math.min(iw, anchor.x));
      const ay = Math.max(0, Math.min(ih, anchor.y));
      const bx = Math.max(0, Math.min(iw, imgPos.x));
      const by = Math.max(0, Math.min(ih, imgPos.y));
      const w = Math.round(Math.abs(bx - ax)), h = Math.round(Math.abs(by - ay));
      if (w > 0 && h > 0) {
        _pickerSel = { x: Math.round(Math.min(ax, bx)), y: Math.round(Math.min(ay, by)), w, h };
        _pickerSyncInputs();
      }
    } else if (_pickerDrag.type === "move") {
      const dx = Math.round(imgPos.x - _pickerDrag.imgStart.x);
      const dy = Math.round(imgPos.y - _pickerDrag.imgStart.y);
      const nx = Math.max(0, Math.min(iw - _pickerDrag.selStart.w, _pickerDrag.selStart.x + dx));
      const ny = Math.max(0, Math.min(ih - _pickerDrag.selStart.h, _pickerDrag.selStart.y + dy));
      _pickerSel = { x: nx, y: ny, w: _pickerDrag.selStart.w, h: _pickerDrag.selStart.h };
      _pickerSyncInputs();
    }
  }
  _pickerDraw();
});

pickerCanvas.addEventListener("mouseup", (e) => {
  if (_pickerDrag?.type === "select" && _pickerSel && (_pickerSel.w < 2 || _pickerSel.h < 2)) {
    _pickerSel = null;
    _pickerSyncInputs();
    _pickerDraw();
  }
  _pickerDrag = null;
  const rect = pickerCanvas.getBoundingClientRect();
  _pickerUpdateCursor(e.clientX - rect.left, e.clientY - rect.top);
});

pickerCanvas.addEventListener("mouseleave", () => {
  pickerCursorPos.textContent = "—";
  if (_pickerDrag) { _pickerDrag = null; _pickerDraw(); }
});

pickerCanvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  if (!_pickerImg) return;
  const rect = pickerCanvas.getBoundingClientRect();
  const cx = e.clientX - rect.left, cy = e.clientY - rect.top;
  const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
  const newZoom = Math.max(0.1, Math.min(30, _pickerZoom * factor));

  const scale = _pickerZoom * _pickerFitScale;
  const ox = (pickerCanvas.width - _pickerImg.naturalWidth * scale) / 2 + _pickerPan.x;
  const oy = (pickerCanvas.height - _pickerImg.naturalHeight * scale) / 2 + _pickerPan.y;
  const imgX = (cx - ox) / scale, imgY = (cy - oy) / scale;

  _pickerZoom = newZoom;
  const ns = _pickerZoom * _pickerFitScale;
  _pickerPan.x = cx - imgX * ns - (pickerCanvas.width - _pickerImg.naturalWidth * ns) / 2;
  _pickerPan.y = cy - imgY * ns - (pickerCanvas.height - _pickerImg.naturalHeight * ns) / 2;
  pickerZoomEl.textContent = Math.round(_pickerZoom * 100) + "%";
  _pickerDraw();
}, { passive: false });

pickerZoomInBtn.addEventListener("click", () => {
  _pickerZoom = Math.min(30, _pickerZoom * 1.5);
  pickerZoomEl.textContent = Math.round(_pickerZoom * 100) + "%";
  _pickerDraw();
});
pickerZoomOutBtn.addEventListener("click", () => {
  _pickerZoom = Math.max(0.1, _pickerZoom / 1.5);
  pickerZoomEl.textContent = Math.round(_pickerZoom * 100) + "%";
  _pickerDraw();
});
pickerFitBtn.addEventListener("click", () => {
  _pickerZoom = 1.0; _pickerPan = { x: 0, y: 0 };
  pickerZoomEl.textContent = "100%";
  _pickerDraw();
});

document.addEventListener("keydown", (e) => {
  if (pickerOverlay.classList.contains("hidden")) return;
  if (e.code === "Space") {
    _pickerSpaceDown = true;
    pickerCanvasWrap.style.cursor = "grab";
    e.preventDefault();
  }
  if (e.key === "Escape") closePicker();
});
document.addEventListener("keyup", (e) => {
  if (e.code === "Space") {
    _pickerSpaceDown = false;
    pickerCanvasWrap.style.cursor = _pickerDrag?.type === "pan" ? "grabbing" : "crosshair";
  }
});

function openPicker() {
  const monIdx = parseInt(cfgMonitorSelect.value, 10) || 0;
  const delayMs = Math.round((currentConfig.pre_screenshot_delay ?? 2.0) * 1000);

  _pickerZoom = 1.0; _pickerPan = { x: 0, y: 0 }; _pickerFitScale = 1.0;
  _pickerImg = null; _pickerDrag = null; _pickerSpaceDown = false;
  pickerZoomEl.textContent = "100%";
  clearTimeout(_pickerCaptureTimeout); clearInterval(_pickerCountInterval);

  // Pre-fill selection from clip inputs
  const cx = parseInt(cfgClipX.value, 10), cy = parseInt(cfgClipY.value, 10);
  const cw = parseInt(cfgClipW.value, 10), ch = parseInt(cfgClipH.value, 10);
  _pickerSel = (!isNaN(cx) && !isNaN(cy) && cw > 0 && ch > 0) ? { x: cx, y: cy, w: cw, h: ch } : null;
  _pickerSyncInputs();

  pickerCanvas.classList.add("hidden");
  pickerOverlay.classList.remove("hidden");
  pickerCursorPos.textContent = "—";

  pickerCanvas.width = pickerCanvasWrap.clientWidth || pickerCanvasWrap.offsetWidth;
  pickerCanvas.height = pickerCanvasWrap.clientHeight || pickerCanvasWrap.offsetHeight;
  _pickerCtx = pickerCanvas.getContext("2d");

  const deadline = Date.now() + delayMs;
  const updateCountdown = () => {
    const remaining = Math.max(0, deadline - Date.now()) / 1000;
    pickerLoadingEl.textContent = `Capturing in ${remaining.toFixed(1)}s`;
  };
  updateCountdown();
  pickerLoadingEl.classList.remove("hidden");
  _pickerCountInterval = setInterval(updateCountdown, 100);

  _pickerCaptureTimeout = setTimeout(() => {
    clearInterval(_pickerCountInterval);
    _pickerCountInterval = null;
    pickerLoadingEl.textContent = "Capturing screen…";

    invoke("capture_monitor_preview", { monitorIdx: monIdx })
      .then(dataUrl => {
        const img = new Image();
        img.onload = () => {
          _pickerImg = img;
          _pickerFitScale = Math.min(
            pickerCanvas.width / img.naturalWidth,
            pickerCanvas.height / img.naturalHeight,
          );
          pickerLoadingEl.classList.add("hidden");
          pickerCanvas.classList.remove("hidden");
          _pickerDraw();
        };
        img.onerror = () => { pickerLoadingEl.textContent = "Failed to load preview image"; };
        img.src = dataUrl;
      })
      .catch(e => { pickerLoadingEl.textContent = `Capture failed: ${e}`; });
  }, delayMs);
}

function closePicker() {
  clearTimeout(_pickerCaptureTimeout); _pickerCaptureTimeout = null;
  clearInterval(_pickerCountInterval); _pickerCountInterval = null;
  pickerOverlay.classList.add("hidden");
}

function applyPicker() {
  if (_pickerSel) {
    cfgClipX.value = _pickerSel.x; cfgClipY.value = _pickerSel.y;
    cfgClipW.value = _pickerSel.w; cfgClipH.value = _pickerSel.h;
  }
  closePicker();
}

pickerCancelBtn.addEventListener("click", closePicker);
pickerApplyBtn.addEventListener("click", applyPicker);

// --- Subtitle row divider ---
const SUBTITLE_HEIGHT_KEY = "lpc_subtitle_height";
const DEFAULT_SUBTITLE_HEIGHT = 80;
const MIN_SUBTITLE_HEIGHT = 40;

let subtitlePanelHeight = parseInt(localStorage.getItem(SUBTITLE_HEIGHT_KEY) ?? String(DEFAULT_SUBTITLE_HEIGHT), 10);

function applySubtitleHeight(h) {
  subtitlePanelEl.style.height = h + "px";
}

// --- Subtitle mode ---
function applySubtitleMode(mode) {
  subtitleMode = mode;
  if (mode === "separated") {
    leftPanelEl.classList.add("subtitle-separated");
    applySubtitleHeight(subtitlePanelHeight);
  } else {
    leftPanelEl.classList.remove("subtitle-separated");
  }
  window.setSubtitleMode?.(mode);
}

applySubtitleMode(subtitleMode);

subtitleRowDivider.addEventListener("mousedown", (e) => {
  e.preventDefault();
  const startY = e.clientY;
  const startH = subtitlePanelEl.offsetHeight;

  subtitleRowDivider.classList.add("dragging");

  function onMove(e) {
    const maxH = leftPanelEl.offsetHeight * 0.5;
    const newH = Math.max(MIN_SUBTITLE_HEIGHT, Math.min(maxH, startH - (e.clientY - startY)));
    subtitlePanelHeight = newH;
    applySubtitleHeight(newH);
  }

  function onUp() {
    subtitleRowDivider.classList.remove("dragging");
    localStorage.setItem(SUBTITLE_HEIGHT_KEY, String(subtitlePanelHeight));
    document.removeEventListener("mousemove", onMove);
    document.removeEventListener("mouseup", onUp);
  }

  document.addEventListener("mousemove", onMove);
  document.addEventListener("mouseup", onUp);
});

// --- Split pane ---
const SPLIT_KEY = 'lpc_split_ratio';
const DEFAULT_RATIO = 0.75;
const MIN_RATIO = 0.2;
const MAX_RATIO = 0.85;

const mainEl     = document.getElementById('main');
const leftPanel  = document.getElementById('left-panel');
const rightPanel = document.getElementById('right-panel');
const dividerEl  = document.getElementById('divider');

function applyPanelSplit(ratio) {
  const available = mainEl.offsetWidth - dividerEl.offsetWidth;
  leftPanel.style.flex  = `0 0 ${ratio * available}px`;
  rightPanel.style.flex = `0 0 ${(1 - ratio) * available}px`;
}

let splitRatio = parseFloat(localStorage.getItem(SPLIT_KEY) ?? String(DEFAULT_RATIO));
applyPanelSplit(splitRatio);
window.addEventListener('resize', () => applyPanelSplit(splitRatio));

dividerEl.addEventListener('mousedown', (e) => {
  e.preventDefault();
  const startX    = e.clientX;
  const startLeft = leftPanel.offsetWidth;
  const available = mainEl.offsetWidth - dividerEl.offsetWidth;

  dividerEl.classList.add('dragging');

  function onMove(e) {
    const newLeft = startLeft + (e.clientX - startX);
    splitRatio = Math.max(MIN_RATIO, Math.min(MAX_RATIO, newLeft / available));
    applyPanelSplit(splitRatio);
  }

  function onUp() {
    dividerEl.classList.remove('dragging');
    localStorage.setItem(SPLIT_KEY, String(splitRatio));
    document.removeEventListener('mousemove', onMove);
    document.removeEventListener('mouseup', onUp);
  }

  document.addEventListener('mousemove', onMove);
  document.addEventListener('mouseup', onUp);
});

// --- Avatar model drag-drop upload ---
// dragover/drop are on document so they fire even if the overlay is not yet
// visible. dragenter uses dataTransfer.types (not items) because WebView2 on
// Windows often exposes empty items during dragenter for external file drags.
let _dragDepth = 0;

document.addEventListener("dragenter", (e) => {
  if (!e.dataTransfer.types.includes("Files")) return;
  if (++_dragDepth === 1) dropOverlay.classList.remove("hidden");
});

document.addEventListener("dragleave", () => {
  if (--_dragDepth <= 0) { _dragDepth = 0; dropOverlay.classList.add("hidden"); }
});

document.addEventListener("dragover", (e) => {
  if (!e.dataTransfer.types.includes("Files")) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = "copy";
});

document.addEventListener("drop", async (e) => {
  e.preventDefault();
  _dragDepth = 0;
  dropOverlay.classList.add("hidden");
  // A .yaml is the configuration of the model with the same name (bones, animations, ...).
  // Models go first, so one dropped together with its configuration is there to receive it.
  const isConfig = (f) => /\.ya?ml$/i.test(f.name);
  const files = [...(e.dataTransfer.files ?? [])]
    .filter(f => /\.(glb|vrm|vrma|ya?ml)$/i.test(f.name))
    .sort((a, b) => isConfig(a) - isConfig(b));
  if (!files.length) return;
  await _uploadModelFiles(files);
});

// Uploads the files in order, makes the last model among them (a .vrma is not one) the
// active one and reloads once, so that new animations are found too.
async function _uploadModelFiles(files) {
  try {
    let data = null;
    let model = null;
    for (const file of files) {
      setPhase(`Uploading ${file.name}…`, "up");
      data = await invoke("upload_model", await file.arrayBuffer(), {
        headers: { "X-Filename": file.name },
      });
      model = data.name ?? model;
    }
    avatarModelNames = _toModelCandidates(data.names ?? []);
    if (model) await invoke("set_config", { data: { active_model: model }, persist: true });
    setPhase("Reloading for new model…", "up");
    setTimeout(() => location.reload(), 500);
  } catch (err) {
    setPhase(`Upload failed: ${err}`, "none");
  }
}
