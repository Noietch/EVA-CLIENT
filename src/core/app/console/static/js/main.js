// main.js: app entry — wires DOM events, exposes inline handlers, boots polling
// (main); tab switching + active-tab thumb + per-tab render dispatch (tabs).
import { $, LIVE, S, apiGet, apiPost, releaseCameraImage, setCommandMetadata } from "./core.js";
import { initLocale } from "./i18n.js";
import { closeChartModal, drawLiveCharts, liveDimsAll, onScrubInput, openChartModal, resetLiveSeries } from "./charts.js";
import { cancelDebugIntent, applyTune, applyManualTune, renderConfig, saveManualHome, manualConnect, manualDisconnect, manualDispatchToggle, enterManualSim, applyStatus, pauseSetup, replayIsLocalMode, resumeSetup, retrySetup, startRunFromDebug, updateGuide } from "./run.js";
import { handleCollectionReviewInput, resetCollectionReviewInput, changeCollectionExportFormat, changeCollectionSlotFilter, changeCollectionSlotPage, clearReviewPlayback, collectConfigured, downloadCollectionAssetsFromHf, downloadCollectionTaskSetFromHf, exportCollectionQuality, installCollectKeyboardControls, pollEpisodeHistory, renderCollect, renderCollectControls, renderRolloutSave, returnReviewToLive, reviewActiveInCurrentTab, saveAnnotation, startCollectFromTab, submitEpisodeNote, submitEpisodeQc, submitQc, toggleCollectionSlotAll, uploadCollectionDatasetToHf, uploadCollectionQuality } from "./collect.js";
import { evalResetOrCancel, evalSetup, evalRunToggle, evalResumeOnEnter, submitEvalScore, loadEvalResults, renderEvalSelectors, loadResultsAll, tpSeek, tpToggle, trialPopClose } from "./eval.js";
import { handleVisibilityChange, replayPlay, replayStop, replayToggle, seekReplay, loop, pollFrame, pollScene, refreshCameraStreams, exitReplayMode } from "./replay.js";
import { pollRlSeries, renderRlConfig, renderRlStatus } from "./rl.js";
import { initDashboard, loadDashboard } from "./dashboard.js";
import { closeLocalHistoryView } from "./local_history.js";

const FIXED_COMMANDS = {
  "b-run": "web:run",
  "b-reset": "web:console_reset",
  "b-step": "web:step_infer",
  "b-commit": "web:step_commit",
  "b-step-halt": "web:step_cancel",
  "b-step-reset": "web:console_reset",
  "b-replay-run": "web:run",
  "b-replay-reset": "web:console_reset",
  "b-replay-step": "web:step_infer",
  "b-replay-commit": "web:step_commit",
  "b-replay-step-halt": "web:step_cancel",
  "b-replay-step-reset": "web:console_reset",
  "be-setup": "web:warmup",
  "be-run": "web:start",
  "be-reset": "web:reset",
  "bm-connect": "web:connect",
  "bm-send": "web:manual_send",
  "bm-home": "web:manual_home",
  "bm-save-target": "web:manual_save_home:{payload}",
  "bm-save-measured": "web:manual_save_home:{payload}",
  "b-collect-toggle": "web:collect_start|web:operator_action:accept:ui",
  "b-collect-cancel": "web:collect_cancel",
  "b-collect-home": "web:collect_home",
  "rl-b-setup": "web:rl_setup",
  "rl-b-run": "web:run",
  "rl-b-reset": "web:console_reset",
  "rl-b-intervene": "web:halt",
  "rl-b-accept": "web:run",
  "rl-b-abandon": "web:rollout_intervention_abandon",
  "rl-b-save": "web:rollout_save",
  "rl-hil-enable": "web:rollout_intervention_enabled:{enabled}",
};

function annotateFixedCommands() {
  Object.entries(FIXED_COMMANDS).forEach(([id, command]) => {
    setCommandMetadata($(id), command, command.includes("{"));
  });
  document.querySelectorAll(".tab[data-tab]").forEach((tab) => {
    setCommandMetadata(tab, `web:tab_switch:${tab.dataset.tab}`);
  });
  setCommandMetadata($("mode-list"), "web:select_mode:{mode}", true);
  setCommandMetadata($("strategy-list"), "web:select_strategy:{strategy}", true);
  setCommandMetadata($("prompt-list"), "web:switch_task:{task}", true);
  setCommandMetadata($("rl-task-list"), "web:rl_select_task:{task}", true);
  setCommandMetadata($("rl-policy-list"), "web:rl_select_policy:{slot}", true);
  setCommandMetadata($("rl-critic-list"), "web:rl_select_critic:{slot}", true);
  setCommandMetadata($("scrub-range"), "web:replay_seek:{frame}", true);
}

initLocale();

// Capture outside presses before the 3D canvas handles its pointer events.
document.addEventListener("pointerdown", (event) => {
  document.querySelectorAll(".debug-composer details[open]").forEach((menu) => {
    if (!menu.contains(event.target)) menu.open = false;
  });
}, true);

// ===== tabs =====
function moveTabThumb() {
    const thumb = $("tab-thumb");
    const active = document.querySelector(".tab.active");
    if (!thumb || !active) return;
    thumb.style.setProperty("--thumb-x", active.offsetLeft + "px");
    thumb.style.setProperty("--thumb-w", active.offsetWidth + "px");
    thumb.classList.add("ready");
    const tabs = active.parentElement;
    if (tabs && tabs.scrollWidth > tabs.clientWidth) {
      tabs.scrollTo({
        left: active.offsetLeft - (tabs.clientWidth - active.offsetWidth) / 2,
        behavior: "smooth",
      });
    }
  }

function relocateCanvas(tab) {
    const stage = $("stage");
    if (!stage) return;
    // RESULT is a browser-style tab with no live stage; park the stage in the hidden
    // DEBUG view so its single WebGL context stays alive. EVAL and RL host the same
    // live stage in their dedicated right columns.
    let host;
    if (tab === "result" || tab === "dashboard") host = $("view-debug");
    else if (tab === "eval") host = $("eval-replay-col");
    else if (tab === "rl") host = $("rl-stage-col");
    else host = $("view-" + tab);
    if (host && stage.parentElement !== host) host.appendChild(stage);
    const collectReview = tab === "collect" && LIVE.replayOwner === "collect";
    const showSeries = tab === "rl" || tab === "replay" || collectReview ||
      (tab === "debug" && LIVE.replayOwner === "rollout");
    stage.classList.toggle("no-series", !showSeries);
    stage.classList.toggle("collect-review", collectReview);
    const rlReplay = tab === "rl" && LIVE.replayMode && LIVE.replayOwner === "rl";
    stage.classList.toggle("rl-live", tab === "rl" && !rlReplay);
    stage.classList.toggle("rl-replay", rlReplay);
    if (window.Scene3D && Scene3D.resize) requestAnimationFrame(() => Scene3D.resize());
    if (typeof drawLiveCharts === "function") requestAnimationFrame(() => drawLiveCharts());
  }

function borrowDebugPanels() {}

function restoreDebugPanels() {}

function disarmCollectArm() {
    if (!S.collectArmEnabled) return;
    S.collectArmEnabled = false;
    S.collectToggleBusy = null;
  }

function afterWindowLoad(fn) {
    if (document.readyState === "complete") {
      fn();
      return;
    }
    window.addEventListener("load", fn, { once: true });
  }

function closeMediaStreams() {
    closeTeleopFeedbackStream();
    document.querySelectorAll("img.cam").forEach(releaseCameraImage);
    document.querySelectorAll("video.cam, video.tp-cam").forEach((video) => {
      video.pause();
      video.removeAttribute("src");
      video.load();
    });
  }

let teleopFeedbackSource = null;

function closeTeleopFeedbackStream() {
    if (!teleopFeedbackSource) return;
    teleopFeedbackSource.close();
    teleopFeedbackSource = null;
}

function startTeleopFeedbackStream() {
    const controls = S.CFG && S.CFG.collection && S.CFG.collection.controls;
    if (!controls || controls.mode !== "vr" || !window.EventSource || teleopFeedbackSource) return;
    teleopFeedbackSource = new EventSource("/api/teleop/feedback");
    teleopFeedbackSource.onopen = () => resetCollectionReviewInput();
    teleopFeedbackSource.onmessage = (event) => {
      try {
        const feedback = JSON.parse(event.data);
        handleCollectionReviewInput(feedback);
        S.TELEOP_FEEDBACK = feedback;
        S.STATUS.teleop = { ...(S.STATUS.teleop || {}), ...feedback };
        renderCollectControls();
        if (S.ACTIVE_TAB === "collect") updateGuide();
      } catch {}
    };
    // EventSource reconnects automatically. Keep the last valid snapshot visible
    // during a short reconnect instead of replacing it with a stale 1 Hz status.
    teleopFeedbackSource.onerror = () => resetCollectionReviewInput();
}

// #trial-pop is a single shared node used only by RESULT now: its detail view docks it
// into #rv-detail-replay; anything else parks it on .workspace as a floating popup
// fallback. Move it to the right host for the active tab, dropping .open so no stale
// popup lingers. (EVAL no longer uses it — its right column shows the live #stage.)
function relocateTrialPop(tab) {
    const pop = $("trial-pop");
    if (!pop) return;
    const host = tab === "result" ? $("rv-detail-replay")
      : document.querySelector(".workspace");
    if (host && pop.parentElement !== host) {
      pop.classList.remove("open");
      host.appendChild(pop);
    }
  }

function setActiveTab(tab) {
    if (tab !== "debug") closeLocalHistoryView();
    if (tab !== "collect") disarmCollectArm();
    const leavingCollectReview = S.ACTIVE_TAB === "collect" && tab !== "collect" &&
      LIVE.replayOwner === "collect";
    S.ACTIVE_TAB = tab;
    if (S.reviewKind && !reviewActiveInCurrentTab()) {
      clearReviewPlayback();
    }
    if (leavingCollectReview) exitReplayMode();
    // Leaving REPLAY: drop the one-shot replay series + scrub clock so DEBUG/MANUAL/
    // EVAL start from a clean live buffer instead of replaying the loaded episode. The
    // backend tab_switch also unmounts replay_source whenever the destination isn't
    // REPLAY, so a loaded QC episode can't hijack EVAL/DEBUG via is_replay().
    if (tab !== "replay" && (LIVE.replayMode || S.replaySeriesKey !== null)) {
      S.replaySeriesKey = null;
      S._replayModePushed = false;
      exitReplayMode();
    }
    document.querySelectorAll(".tab").forEach((x) => {
      x.classList.toggle("active", x.dataset.tab === tab);
    });
    moveTabThumb();
    document.querySelectorAll(".view").forEach((x) => x.classList.remove("active"));
    // COLLECT keeps the DEBUG canvas/observation layout but owns a separate left
    // control column. REPLAY has its own control view and only reuses the WebGL canvas.
    const viewTab = tab === "collect" ? "debug" : tab;
    $("view-" + viewTab).classList.add("active");
    $("guidebar").style.display = tab === "dashboard" ? "none" : "";
    const transferInfo = $("collect-transfer-info");
    transferInfo.style.display = tab === "collect" && transferInfo.textContent ? "" : "none";
    if (viewTab === "debug") {
      $("view-debug").classList.toggle("collect-mode", tab === "collect");
    }
    relocateCanvas(viewTab);
    relocateTrialPop(tab);
    // EVAL borrows DEBUG's GRIPPER panel; any other tab restores it to DEBUG first so it
    // renders in its native column.
    if (tab === "eval") borrowDebugPanels();
    else restoreDebugPanels();
    // The MJPEG <img>s persist across tabs; force them to reconnect so a tab whose
    // source has no live frames doesn't keep painting the previous tab's last frame.
    refreshCameraStreams();
    renderConfig();
    annotateFixedCommands();
    // MANUAL opens straight into SIM-debug: entering the tab activates manual mode
    // so the sliders drive the sim/3D preview immediately. Connecting to the REAL
    // robot is a separate, optional step gated on the backend's live link state.
    if (tab === "manual") enterManualSim();
    if (tab === "rl") renderRlConfig();
    if (tab === "eval") { renderEvalSelectors(); loadEvalResults().then(evalResumeOnEnter); }
    if (tab === "result") { loadResultsAll(); }
    if (tab === "dashboard") { loadDashboard(true); }
    updateGuide();
    renderCollect();
    // History is scoped to the visible collection/RL workspace and loaded outside
    // the status heartbeat. Force one refresh when entering either tab so a cached
    // snapshot never hides a newly saved episode for the whole polling interval.
    pollEpisodeHistory(true);
  }

async function openCollectRobotReplay() {
    const episode = S.collectReplayEpisode;
    const datasetDir = (S.collectionSlots.datasetDir || (S.STATUS.collect || {}).dataset_dir || "").trim();
    if (episode == null || !datasetDir || !S.STATUS.transport_connected) return;
    const button = $("review-robot-replay");
    if (button) button.disabled = true;
    S.pendingQcLoad = { dir: datasetDir, episode };
    S.qcMode = false;
    S._setupFired = false;
    S._setupPaused = false;
    try {
      await apiPost("/api/tab_switch", { tab: "replay" });
      await apiPost("/api/select_mode", { mode: "real" });
      S.STATUS.cli_mode = "real";
      setActiveTab("replay");
    } catch (error) {
      S.pendingQcLoad = null;
      const status = $("collect-err");
      if (status) status.textContent = error.message || "Unable to open robot replay";
      if (button) button.disabled = false;
    }
  }

// ===== main =====

"use strict";

async function waitForBootApi(path) {
    for (;;) {
      try {
        return await apiGet(path, { timeoutMs: 2000 });
      } catch (error) {
        // The browser can be opened a moment before EVA finishes binding the
        // console port, or while the process is restarting. Keep boot pending
        // and recover automatically instead of leaving a permanent spinner.
        await new Promise((resolve) => setTimeout(resolve, 500));
      }
    }
  }

// Expose handlers referenced by inline on* attributes in index.html.
Object.assign(window, { tpToggle, tpSeek, trialPopClose, replayToggle });

async function boot() {
    S.CFG = await waitForBootApi("/api/config");
    try {
      S.SCENE_PLAN = await apiGet("/api/scene_plan");
    } catch {
      S.SCENE_PLAN = { ok: false, tasks: [], scenes: [], positions: [], objects: [] };
    }
    initDashboard();
    installCollectKeyboardControls();
    startTeleopFeedbackStream();
    // EVAL/RESULT use inline onclick handlers; expose them.
    window.tpToggle = tpToggle; window.tpSeek = tpSeek;
    window.trialPopClose = trialPopClose;
    const s = await waitForBootApi("/api/status");
    applyStatus(s);
    renderConfig();
    renderRlStatus(s);
    if (!collectConfigured()) {
      document.querySelector('.tab[data-tab="collect"]').classList.add("disabled");
    }
    if (!(S.CFG.rl && S.CFG.rl.enabled)) {
      document.querySelector('.tab[data-tab="rl"]').classList.add("disabled");
    }
    // The backend context starts on the same configured workspace.
    const initialTab = S.CFG.initial_tab || "debug";
    if (initialTab !== S.ACTIVE_TAB) {
      setActiveTab(initialTab);
    }
    annotateFixedCommands();
    // stage scrub bar + per-chart ALL toggles
    $("scrub-range").addEventListener("input", (e) => onScrubInput(e.target.value));
    $("action-all").addEventListener("click", () => liveDimsAll("a"));
    $("state-all").addEventListener("click", () => liveDimsAll("s"));
    // expand a chart into the big-view modal
    $("action-expand").addEventListener("click", () => openChartModal("a"));
    $("state-expand").addEventListener("click", () => openChartModal("s"));
    $("critic-expand").addEventListener("click", () => openChartModal("c"));
    $("chart-modal-all").addEventListener("click", () => { if (S.chartModalWhich) liveDimsAll(S.chartModalWhich); });
    $("chart-modal-close").addEventListener("click", closeChartModal);
    $("chart-modal").addEventListener("click", (e) => { if (e.target === $("chart-modal")) closeChartModal(); });
    // keep the 3D + charts crisp when the stage row geometry changes
    if (window.ResizeObserver) {
      const ro = new ResizeObserver(() => {
        if (window.Scene3D && Scene3D.resize) Scene3D.resize();
        drawLiveCharts();
      });
      ro.observe($("stage"));
      ro.observe($("canvas-col"));
    }
    resetLiveSeries();
    requestAnimationFrame(moveTabThumb);
    window.addEventListener("resize", moveTabThumb);
    window.addEventListener("pagehide", closeMediaStreams);
    window.addEventListener("beforeunload", closeMediaStreams);
    document.addEventListener("visibilitychange", handleVisibilityChange);
    // /api/status is also the run watchdog heartbeat. One request per second is
    // enough to keep the 3s watchdog fed while avoiding repeated transfer/render
    // of the same large status snapshot. The request timeout leaves room for a
    // retry before the watchdog window expires when the server is briefly busy.
    const STATUS_POLL_MS = 1000;
    const STATUS_REQUEST_TIMEOUT_MS = 1500;
    loop(async () => {
      try {
        const status = await apiGet("/api/status", { timeoutMs: STATUS_REQUEST_TIMEOUT_MS });
        const connectionError = $("debug-prompt-status");
        if (connectionError?.dataset.connectionLost === "1") {
          connectionError.dataset.connectionLost = "";
          connectionError.hidden = true;
          connectionError.textContent = "";
        }
        applyStatus(status);
        renderRlStatus(status);
      } catch {
        if (S.ACTIVE_TAB === "debug") {
          cancelDebugIntent();
          const error = $("debug-prompt-status");
          error.dataset.connectionLost = "1";
          error.textContent = "Connection lost. Reconnecting…";
          error.hidden = false;
        }
      }
    }, STATUS_POLL_MS);
    // The loader itself enforces a 5s minimum interval; this lightweight scheduler
    // notices tab switches without adding another high-rate request stream.
    loop(pollEpisodeHistory, 1000);
    loop(pollRlSeries, 100);
    afterWindowLoad(() => loop(pollFrame, 200));
    loop(pollScene, 80);
  }

document.querySelectorAll(".tab").forEach((t) => {
    t.addEventListener("click", async () => {
      if (t.classList.contains("disabled")) return;
      const tab = t.dataset.tab;
      if (tab === S.ACTIVE_TAB || S.tabSwitchPending) return;
      // Release MJPEG slots before the switch POST needs a browser connection.
      S.tabSwitchPending = true;
      cancelDebugIntent();
      closeMediaStreams();
      try {
        // A direct tab click is plain browsing, so clear QC mode here.
        S.qcMode = false;
        S.pendingQcLoad = null;
        // Soft reset on every tab switch. COLLECT teleop is armed only after the
        // local motion gate is switched on; START RECORD still controls recording.
        if (tab !== "collect") disarmCollectArm();
        const switched = await apiPost("/api/tab_switch", { tab });
        if (switched && switched.ok === false) throw new Error(switched.error || "Tab switch failed");
        // Leaving MANUAL: drop both the SIM-debug flag and any real-robot link so
        // re-entering starts fresh (SIM debug auto-arms, REAL needs CONNECT again).
        S.manualActive = false;
        S.realRequested = false;
        S.realConnected = false;
        S.manualDispatching = false;
        S.manualDispatchStopPending = false;
        // Switching away mid-setup: abort the in-flight setup (halt interrupts the running
        // reset/warmup motion and clears it) so the new tab starts from a clean idle state
        // instead of finishing a setup for the tab we just left. _setupFired stays true so
        // it doesn't immediately re-fire; clear any pause latch so the new tab can auto-setup.
        if (S.STATUS && S.STATUS.setup_stage) { apiPost("/api/halt"); S._setupFired = true; }
        S._setupPaused = false;
        setActiveTab(tab);
      } catch (error) {
        $("gb-msg").textContent = "切换失败：" + error.message;
      } finally {
        S.tabSwitchPending = false;
      }
    });
  });
$("b-run").onclick    = () => {
    if (S.runToggleBusy !== null) return;
    const live = S.STATUS.session_status === "running";
    S.runToggleBusy = !live;
    applyStatus(S.STATUS);
    setTimeout(() => {
      if (S.runToggleBusy !== null) { S.runToggleBusy = null; applyStatus(S.STATUS); }
    }, 1500);
    if (S.ACTIVE_TAB === "manual" && !live) {
      S.realRequested = true;
      applyStatus(S.STATUS);
    }
    return live ? apiPost("/api/operator_action", { intent: "start" }) : startRunFromDebug();
  };
$("b-reset").onclick  = () => { cancelDebugIntent(); return apiPost("/api/reset"); };
$("b-step").onclick   = () => apiPost("/api/step_infer");
$("b-tune-apply").onclick = applyTune;
$("b-commit").onclick = () => apiPost("/api/step_commit");
$("b-step-halt").onclick = () => apiPost("/api/halt");
$("b-step-reset").onclick = () => apiPost("/api/reset");
$("b-replay-run").onclick    = () => {
    if (replayIsLocalMode()) {
      LIVE.playing ? replayStop() : replayPlay();
      return;
    }
    return S.STATUS.session_status === "running" ? apiPost("/api/halt") : apiPost("/api/run");
  };
$("b-replay-reset").onclick  = () => {
    if (replayIsLocalMode()) {
      replayStop();
      seekReplay(0);
      return;
    }
    return apiPost("/api/reset");
  };
$("be-run").onclick    = () => evalRunToggle();
$("be-setup").onclick  = () => evalSetup(true);
$("be-reset").onclick  = () => evalResetOrCancel();
$("be-submit").onclick = () => submitEvalScore();
$("b-collect-toggle").onclick = () => {
    if (S.collectToggleBusy !== null) return;
    const live = !!(S.STATUS.collect && S.STATUS.collect.collecting);
    if (!live && !S.collectArmEnabled) {
      renderCollect();
      updateGuide();
      return;
    }
    S.collectToggleBusy = !live;
    renderCollect();
    // Normal release is by the status poll once `collecting` matches the target. This
    // fallback covers a backend refusal (queue full, logging off) where it never flips,
    // so the button can't latch disabled forever.
    setTimeout(() => {
      if (S.collectToggleBusy !== null) { S.collectToggleBusy = null; renderCollect(); }
    }, 1500);
    return live ? apiPost("/api/operator_action", { intent: "accept" }) : startCollectFromTab();
  };
$("collect-arm-enable").onchange = () => {
    const enabled = $("collect-arm-enable").checked;
    S.collectArmEnabled = enabled && S.ACTIVE_TAB === "collect";
    if (!enabled) S.collectToggleBusy = null;
    renderCollect();
    updateGuide();
    apiPost("/api/collect_arm", { enabled: S.collectArmEnabled });
  };
$("b-collect-cancel").onclick = () => {
    renderCollect();
    return apiPost("/api/operator_action", { intent: "cancel" });
  };
$("b-collect-home").onclick = () => {
    if (S.collectHomeBusy) return;
    S.collectHomeBusy = true;
    renderCollect();
    return apiPost("/api/collect_home").catch(() => {
      S.collectHomeBusy = false;
      renderCollect();
    });
  };
$("b-collect-qc-pass").onclick = () => submitEpisodeQc("collect", "pass");
$("b-collect-qc-unreviewed").onclick = () => submitEpisodeQc("collect", "unreviewed");
$("b-goto-qc").onclick = () => submitEpisodeQc("collect", "fail");
$("b-collect-note-save").onclick = () => submitEpisodeNote("collect");
$("collect-slot-scene-filter").onchange = (event) => {
  changeCollectionSlotFilter("scene", event.target.value);
};

$("collect-slot-task-filter").onchange = (event) => {
  changeCollectionSlotFilter("task", event.target.value);
};
$("b-collect-slot-prev").onclick = () => changeCollectionSlotPage(-1);
$("b-collect-slot-next").onclick = () => changeCollectionSlotPage(1);
$("b-collect-quality-export").onclick = exportCollectionQuality;
$("collect-export-format").onchange = changeCollectionExportFormat;
$("b-collect-dataset-upload").onclick = uploadCollectionDatasetToHf;
$("b-collect-assets-download").onclick = downloadCollectionAssetsFromHf;
$("b-collect-task-set-download").onclick = downloadCollectionTaskSetFromHf;
$("review-return-live").onclick = returnReviewToLive;
$("review-robot-replay").onclick = openCollectRobotReplay;
$("replay-b-qc-pass").onclick = () => submitQc("pass");
$("replay-b-qc-fail").onclick = () => submitQc("fail");
$("replay-b-anno-save").onclick = () => saveAnnotation();
$("collect-queue-toggle").onclick = () => {
    toggleCollectionSlotAll();
  };
document.querySelector("#panel-setup .auto-setup-row").onclick = () => {
    if ($("panel-setup").dataset.st === "error") retrySetup();
  };
const replaySetupRow = document.querySelector("#replay-panel-config .auto-setup-row");
if (replaySetupRow) {
  replaySetupRow.onclick = () => {
    if ($("replay-panel-config").dataset.st === "error") retrySetup();
  };
}
document.querySelector("#eval-panel-setup .auto-setup-row").onclick = () => {
    if ($("eval-panel-setup").dataset.st === "error") evalSetup(true);
  };
$("b-setup-pause").onclick = pauseSetup;
$("b-setup-resume").onclick = resumeSetup;
$("b-setup-retry").onclick = retrySetup;
if ($("b-replay-setup-pause")) $("b-replay-setup-pause").onclick = pauseSetup;
if ($("b-replay-setup-resume")) $("b-replay-setup-resume").onclick = resumeSetup;
if ($("b-replay-setup-retry")) $("b-replay-setup-retry").onclick = retrySetup;
$("bm-connect").onclick = () => (S.realRequested ? manualDisconnect() : manualConnect());
$("bm-send").onclick = manualDispatchToggle;
$("bm-save-target").onclick = () => saveManualHome("target");
$("bm-save-measured").onclick = () => saveManualHome("measured");
$("bm-home").onclick  = () => apiPost("/api/manual_home");
$("b-manual-tune-apply").onclick = applyManualTune;
$("manual-tune-publish-rate").onkeydown = (e) => { if (e.key === "Enter") applyManualTune(); };
export { setActiveTab };
boot();
