// run.js: run lifecycle / status / UI-mode / panel orchestration (run);
// config & tuning panel (config); manual sim/connection control (manual).
import { $, LIVE, RUN_CONTROLS, S, apiPost, setCommandMetadata } from "./core.js";
import { updateScrub } from "./charts.js";
import { renderDeviceSettings } from "./device.js";
import { t } from "./i18n.js";
import { applyLocalHistoryStatus, initLocalHistory } from "./local_history.js";
import {
  collectEnabled, dotClass, loadAnnotation, renderCollect, renderRolloutSave,
  selectCollectionDataset,
} from "./collect.js";
import { applyEvalStatus, evalCfg, evalEnabled } from "./eval.js";
import { maybeSyncReplayPlayer, loadMountedReplaySeries, replayStop } from "./replay.js";

// ===== run =====

// A send is an explicit intent; polling may finish setup, but can dispatch it only once.
let debugIntent = null;
let debugDispatch = null;
let debugRequestBusy = false;
let debugModelPending = null;
let debugDefaultModePending = false;
let debugPausedIntent = null;
let debugPausedReset = false;
let debugNewRunPending = null;
let debugModePending = null;

async function changeDebugMode(mode) {
  if (debugModePending || debugNewRunPending || mode === uiMode(S.STATUS.cli_mode)) return;
  cancelDebugIntent();
  debugDispatch = null;
  debugModePending = { mode, started: Date.now() };
  S._setupPaused = false;
  mark("mode-list", "mode", mode);
  syncDebugComposer(S.STATUS);
  try {
    const result = await apiPost("/api/select_mode", { mode });
    if (result?.ok === false) throw new Error(result.error || "Permission switch failed");
  } catch (error) {
    debugModePending = null;
    mark("mode-list", "mode", uiMode(S.STATUS.cli_mode));
    debugPromptError(error.message);
    syncDebugComposer(S.STATUS);
  }
}

async function newDebugRun() {
  const status = S.STATUS || {};
  if (debugModePending || debugNewRunPending || debugRequestBusy || debugIntent || debugDispatch || status.setup_stage ||
      status.step_operation || status.session_status === "running" || status.local_history?.rollout_id) return;
  cancelDebugIntent();
  const input = $("debug-prompt-input");
  debugNewRunPending = { generation: Number(status.local_history?.generation || 0), started: Date.now(), prompt: input.value };
  S.debugNewRunPending = true;
  S._setupPaused = false;
  syncDebugComposer(status);
  try {
    const result = await apiPost("/api/new_debug_run", {});
    if (!result.ok) throw new Error(result.error || "Unable to create a new run");
    input.value = "";
    input.dataset.dirty = "1";
    input.focus();
    debugPromptError("");
  } catch (error) {
    debugNewRunPending = null;
    S.debugNewRunPending = false;
    debugPromptError(error.message);
    syncDebugComposer(S.STATUS);
  }
}

function cancelDebugIntent() {
  debugIntent = null;
  debugPausedIntent = null;
  if (debugDispatch) debugDispatch.autoContinue = false;
}

function syncDebugDefaultMode(status) {
  if (!S.CFG || !status?.cli_mode || S.ACTIVE_TAB !== "debug" || evalEnabled()) return;
  if (["real", "step"].includes(uiMode(status.cli_mode))) { debugDefaultModePending = false; return; }
  if (debugDefaultModePending) return;
  debugDefaultModePending = true;
  const mode = (S.CFG.modes || []).includes("step") ? "step" : "real";
  apiPost("/api/select_mode", { mode }).catch(() => { debugDefaultModePending = false; });
}

function syncDebugModelSelection(status) {
  const select = $("debug-model-list");
  if (!select) return;
  const index = Number(status.model_index ?? 0);
  if (debugModelPending) {
    if (index === debugModelPending.index) debugModelPending = null;
    else if (Date.now() - debugModelPending.started > 10000) {
      debugModelPending = null;
      debugPromptError("模型切换超时，请重试");
    }
  }
  if (!debugModelPending) select.value = String(index);
  const name = select.selectedOptions?.[0]?.textContent || "Model";
  select.title = name;
  select.style.width = Math.min(160, Math.max(80, name.length * 7 + 32)) + "px";
  select.disabled = !!debugModePending || !!debugModelPending || debugRequestBusy || !!debugDispatch ||
    status.session_status === "running" || ["starting", "running", "stopping", "resetting"].includes(status.web_phase);
}

function renderDebugModels() {
  const select = $("debug-model-list");
  if (!select) return;
  select.parentElement.hidden = evalEnabled();
  const models = S.CFG.models || [{ index: 0, name: S.CFG.policy?.type || "Model" }];
  select.replaceChildren();
  models.forEach((model) => {
    const option = document.createElement("option");
    option.value = String(model.index);
    option.textContent = model.name;
    select.appendChild(option);
  });
  setCommandMetadata(select, "web:select_model:{index}", true);
  select.onchange = async () => {
    const index = Number(select.value);
    if (index === Number(S.STATUS.model_index ?? 0)) return;
    if (debugModelPending || debugRequestBusy || debugDispatch ||
        S.STATUS.session_status === "running" || ["starting", "running", "stopping", "resetting"].includes(S.STATUS.web_phase)) {
      syncDebugModelSelection(S.STATUS); return;
    }
    cancelDebugIntent();
    debugPromptError("");
    debugModelPending = { index, started: Date.now() };
    syncDebugModelSelection(S.STATUS);
    syncDebugComposer(S.STATUS);
    try {
      const result = await apiPost("/api/select_model", { index });
      if (result && result.ok === false) throw new Error(result.error || "Model switch failed");
    } catch (error) {
      debugModelPending = null;
      debugPromptError(error.message);
      syncDebugModelSelection(S.STATUS);
      syncDebugComposer(S.STATUS);
    }
  };
  syncDebugModelSelection(S.STATUS || {});
}

function debugPromptError(message) {
  const status = $("debug-prompt-status");
  status.hidden = !message;
  status.textContent = message || "";
}

async function dispatchDebugAction(kind) {
  debugIntent = null;
  debugRequestBusy = true;
  debugDispatch = { kind, started: Date.now(), previewVersion: Number(S.STATUS.step_preview_version || 0),
    autoContinue: kind === "approve", endStep: Number(S.STATUS.step_index || 0) + Number(S.STATUS.pending_chunk || 0) };
  syncDebugComposer(S.STATUS);
  try {
    const paths = { run: "/api/run", preview: "/api/step_infer", approve: "/api/step_commit", stop: "/api/halt" };
    const result = await apiPost(paths[kind]);
    if (result && result.ok === false) throw new Error(result.error || "Command failed");
  } catch (error) {
    debugDispatch = null;
    debugPromptError(error.message);
  } finally {
    debugRequestBusy = false;
    syncDebugComposer(S.STATUS);
  }
}

function syncDebugComposer(status) {
  const button = $("debug-prompt-apply");
  if (!button || !status) return;
  if (S.ACTIVE_TAB !== "debug") { debugIntent = null; return; }
  if (debugModePending && uiMode(status.cli_mode) === debugModePending.mode &&
      !status.step_operation && status.session_status !== "running") debugModePending = null;
  if (debugNewRunPending) {
    if (Number(status.local_history?.generation || 0) > debugNewRunPending.generation) {
      debugNewRunPending = null;
      S.debugNewRunPending = false;
    } else if (Date.now() - debugNewRunPending.started > 10000) {
      $("debug-prompt-input").value = debugNewRunPending.prompt;
      debugNewRunPending = null;
      S.debugNewRunPending = false;
      debugPromptError("New run could not be created. Please try again.");
    }
  }
  const saving = !!status.local_history?.saving;
  const running = status.session_status === "running";
  const armed = uiMode(status.cli_mode) === "step" && status.pending_chunk != null;
  const stepOperation = status.step_operation || "";
  const displayOperation = stepOperation || (debugDispatch?.kind === "approve" ? "executing" :
    debugDispatch?.kind === "preview" ? "previewing" : "");
  const progress = $("debug-execution-status");
  if (progress) {
    progress.hidden = !debugModePending && !running && !armed && !displayOperation && !saving;
    progress.textContent = debugModePending ? "Switching permissions…" : displayOperation === "executing" ? "Executing approved actions…" :
      displayOperation === "previewing" ? "Requesting next preview…" :
      saving ? "Saving recording…" : running ? "Running…" : armed ? "Preview ready · waiting for approval" : "";
  }
  if (debugDispatch && !debugRequestBusy) {
    const kind = debugDispatch.kind;
    if (kind === "approve" && debugDispatch.autoContinue && status.step_preview_version == null &&
        !armed && !stepOperation && !status.last_error && status.is_setup_done &&
        Number(status.step_index || 0) >= debugDispatch.endStep) {
      void dispatchDebugAction("preview");
      return;
    }
    const nextPreview = armed && !stepOperation && Number(status.step_preview_version || 0) > debugDispatch.previewVersion;
    const approvalDone = status.step_preview_version == null ? !armed :
      nextPreview || (!armed && !stepOperation && !status.local_history?.rollout_id);
    const stopped = !running && !stepOperation && !armed && !status.local_history?.rollout_id;
    if ((kind === "run" && running) || (kind === "preview" && armed && !stepOperation) ||
        (kind === "approve" && approvalDone) || (kind === "stop" && stopped) ||
        status.last_error || Date.now() - debugDispatch.started > 10000) debugDispatch = null;
  }
  if (debugIntent && !debugRequestBusy && !S._setupPaused) {
    const matches = Number(status.model_index ?? 0) === debugIntent.model && status.selected_task === debugIntent.task &&
      uiMode(status.cli_mode) === debugIntent.mode && status.selected_strategy === debugIntent.strategy;
    if (Number(status.model_index ?? 0) !== debugIntent.model) {
      debugPromptError("模型已切换，请重新发送");
      debugIntent = null;
    } else if (status.last_error || Date.now() - debugIntent.started > 120000) {
      debugPromptError(status.last_error || "准备超时，请重试");
      debugIntent = null;
    } else if (matches && debugIntent.selected) {
      $("debug-prompt-input").dataset.dirty = "";
      if (status.is_setup_done && ["ready", "idle"].includes(status.web_phase)) {
        void dispatchDebugAction(debugIntent.mode === "step" ? "preview" : "run");
      }
    }
  }
  const busy = !!debugModePending || debugRequestBusy || !!debugIntent || !!debugDispatch || !!debugModelPending || !!stepOperation || saving || !!debugNewRunPending;
  const newRun = $("debug-new-run");
  if (newRun) newRun.disabled = !!debugModePending || !!debugNewRunPending || debugRequestBusy || !!debugIntent || !!debugDispatch ||
    !!status.setup_stage || !!stepOperation || running || !!status.local_history?.rollout_id;
  const approvalStop = $("debug-approval-stop");
  if (approvalStop) approvalStop.hidden = uiMode(status.cli_mode) !== "step" ||
    !armed || !!displayOperation;
  const preparing = !!status.setup_stage || status.web_phase === "resetting";
  const paused = !!S._setupPaused;
  const stopping = debugDispatch?.kind === "stop";
  const operation = !!stepOperation || ["preview", "approve"].includes(debugDispatch?.kind);
  const action = paused ? "resume" : preparing || operation || running ? "stop" : armed ? "approve" : "send";
  const canStop = !paused && !stopping && (preparing || running || operation && !debugRequestBusy);
  const showBusy = busy && !canStop && !paused;
  button.dataset.action = action;
  const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  icon.setAttribute("viewBox", "0 0 24 24");
  icon.setAttribute("width", "18");
  icon.setAttribute("height", "18");
  icon.setAttribute("aria-hidden", "true");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", showBusy ? "M6 12h12" : action === "pause" ? "M8 5v14M16 5v14" :
    action === "resume" ? "m9 5 10 7-10 7Z" : action === "stop" ? "M6 6h12v12H6z" : action === "approve" ? "m5 12 4 4L19 6" : "M12 19V5m-6 6 6-6 6 6");
  path.setAttribute("fill", action === "stop" && !showBusy ? "currentColor" : "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "2");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  icon.appendChild(path);
  button.replaceChildren(icon);
  button.title = paused && preparing || stopping ? "Stopping…" : saving ? "Saving recording…" : action === "resume" ? "Resume" : canStop ? "Stop" : debugModePending ? "Switching permissions…" : showBusy ? "Preparing…" : action === "stop" ? "Stop" : action === "approve" ? "Approve" : status.local_history?.current_rollout_id ? "Continue run" : uiMode(status.cli_mode) === "step" ? "Preview" : "Run";
  button.setAttribute("aria-label", button.title);
  button.disabled = paused ? preparing : stopping || busy && !canStop;
  $("debug-prompt-input").readOnly = busy || armed || preparing || paused;
}

async function submitDebugPrompt(event) {
  event.preventDefault();
  const status = S.STATUS || {};
  const preparing = !!status.setup_stage || status.web_phase === "resetting";
  if (S._setupPaused) {
    if (!preparing) { resumeSetup(); syncDebugComposer(status); }
    return;
  }
  if (preparing) { pauseSetup(); syncDebugComposer(status); return; }
  if (!debugRequestBusy && (status.step_operation || ["preview", "approve"].includes(debugDispatch?.kind))) {
    cancelDebugIntent(); await dispatchDebugAction("stop"); return;
  }
  if (debugModePending) {
    if (status.session_status === "running") await dispatchDebugAction("stop");
    return;
  }
  if (debugRequestBusy || debugIntent || debugDispatch || debugModelPending || debugNewRunPending || status.local_history?.saving) return;
  debugPromptError("");
  if (status.session_status === "running") { await dispatchDebugAction("stop"); return; }
  if (uiMode(status.cli_mode) === "step" && status.pending_chunk != null) {
    await dispatchDebugAction("approve"); return;
  }
  const input = $("debug-prompt-input");
  const task = input.value.trim();
  if (!task) { debugPromptError("请输入任务指令"); input.focus(); return; }
  if (!status.selected_strategy) { debugPromptError("请选择策略"); $("strategy-list").focus(); return; }
  if (!status.cli_mode || status.cli_mode === "select") { debugPromptError("请选择模式"); return; }
  if (["starting", "stopping", "resetting"].includes(status.web_phase)) return;
  input.value = task;
  input.dataset.dirty = "1";
  debugIntent = { task, model: Number(status.model_index ?? 0), mode: uiMode(status.cli_mode), strategy: status.selected_strategy, started: Date.now(), selected: false };
  debugRequestBusy = true;
  syncDebugComposer(status);
  try {
    if (status.selected_task !== task) {
      const result = await apiPost("/api/select_task", { task });
      if (result && result.ok === false) throw new Error(result.error || "Command failed");
    }
    if (debugIntent) debugIntent.selected = true;
    if (!status.is_setup_done || status.selected_task !== task) S._setupFired = false;
  } catch (error) {
    debugIntent = null;
    debugPromptError(error.message);
  } finally {
    debugRequestBusy = false;
    syncDebugComposer(S.STATUS);
    updateGuide();
  }
}



function formatImageHz(hz) {
    const value = Number(hz);
    return Number.isFinite(value) ? `${value.toFixed(1)} hz` : "— hz";
  }

function startRunFromDebug() {
    apiPost("/api/run");
  }

function replayIsLocalMode() {
    if (S.ACTIVE_TAB !== "replay") return false;
    const m = uiMode((S.STATUS && S.STATUS.cli_mode) || "sim");
    return m !== "real";
  }

function applyRunControlStatus(ids, s) {
    if (ids.run === "b-replay-run") {
      const loaded = LIVE.replayMode && LIVE.n > 0 && !LIVE.replayLoading;
      const ready = !!s.is_setup_done;
      const atEnd = LIVE.cursor >= LIVE.n - 1;
      const resumable = !LIVE.playing && LIVE.cursor > 0 && !atEnd;
      const run = $(ids.run);
      const stepGroup = $(ids.stepGroup);
      const reset = $("b-replay-reset");
      $(ids.runGroup).style.display = "grid";
      if (stepGroup) stepGroup.style.display = "none";
      if (replayIsLocalMode()) {
        run.textContent = LIVE.playing ? t("debug.stop") : (resumable ? t("run.continue") : t("run.replay"));
        run.classList.toggle("primary", !LIVE.playing);
        run.classList.toggle("danger", LIVE.playing);
        run.disabled = !loaded || !ready;
        if (reset) reset.disabled = !loaded || LIVE.playing;
        return;
      }
      const running = s.session_status === "running";
      const continueRun = !running && (s.step_index || 0) > 0;
      run.textContent = running ? t("debug.stop") : (continueRun ? t("run.continue") : t("run.replay"));
      run.classList.toggle("primary", !running);
      run.classList.toggle("danger", running);
      run.disabled = !loaded || (!running && !ready);
      if (reset) reset.disabled = !loaded || running;
      return;
    }
    const m = uiMode(s.cli_mode);
    if (S.ACTIVE_TAB === "manual") renderControl();
    const isStep = m === "step";
    $(ids.runGroup).style.display = isStep ? "none" : "grid";
    $(ids.stepGroup).style.display = isStep ? "block" : "none";

    const armed = s.pending_chunk != null;
    const ss = $(ids.stepState);
    ss.classList.remove("armed", "ok");
    if (armed) {
      ss.textContent = t("run.simPreviewDone", {count: s.pending_chunk || "?"});
      ss.classList.add("armed");
    } else if (s.is_setup_done) {
      ss.textContent = t("run.stepReady");
      ss.classList.add("ok");
    } else {
      ss.textContent = t("run.stepIdle");
    }

    const ready = s.is_setup_done;
    const running = s.session_status === "running";
    const intervention = !!s.rollout_intervention_active;
    const continueRun = !running && ((s.step_index || 0) > 0 || intervention);
    if (ids.run === "b-run") {
      // Single RUN/STOP toggle (mirrors the collect record toggle): one click runs,
      // the next halts. `running` lags the click by a poll, so hold the button busy
      // until the polled state matches the target to stop a stale double-fire.
      if (S.runToggleBusy !== null && running === S.runToggleBusy) S.runToggleBusy = null;
      const busy = S.runToggleBusy !== null;
      const run = $(ids.run);
      run.querySelector(".rec-label").textContent = running
        ? t("debug.stop")
        : (intervention ? t("run.resume") : (continueRun ? t("run.continue") : t("debug.run")));
      run.classList.toggle("recording", running);
      run.classList.toggle("primary", !running);
      run.disabled = busy || (!running && !ready);
      const abandon = $("b-rollout-intervention-abandon");
      if (abandon) {
        abandon.style.display = intervention ? "" : "none";
        abandon.disabled = !intervention;
      }
      $(ids.step).disabled = !ready || running;
      $(ids.commit).disabled = !armed;
      $(ids.stepHalt).disabled = !armed && !running;
      $(ids.stepReset).disabled = false;
      return;
    }
    $(ids.run).textContent = continueRun ? t("run.continue") : t("debug.run");
    $(ids.run).disabled = !ready || running;
    $(ids.run).classList.toggle("live", running);
    $(ids.halt).disabled = !running;
    $(ids.step).disabled = !ready || running;
    $(ids.commit).disabled = !armed;
    $(ids.stepHalt).disabled = !armed && !running;
    $(ids.stepReset).disabled = false;
  }

function syncHilInterventionEnabled(status) {
    const toggle = $("hil-intervention-enable");
    const label = $("hil-intervention-label");
    if (!toggle || !label) return;
    const enabled = !!status.rollout_intervention_enabled;
    const supported = !!status.hil_supported;
    toggle.checked = enabled;
    toggle.disabled = !supported || !!status.rollout_intervention_active;
    label.textContent = supported ? (enabled ? t("run.hilOn") : t("run.hilOff")) : t("run.hilUnavailable");
    toggle.title = status.hil_error || t("run.hilTitle");
    const gate = toggle.closest(".collect-arm-gate");
    if (gate) {
      gate.classList.toggle("on", enabled);
      gate.classList.toggle("disabled", toggle.disabled);
    }
  }

function applyStatus(s) {
    S.STATUS = s;
    syncDebugDefaultMode(s);
    if (!s.setup_stage) S.collectHomeBusy = false;
    S.collectArmEnabled = !!s.collection_teleop_armed;
    // RUN follows the live tail; any other state unlocks the scrub bar for history
    // review. Re-entering RUN re-arms following and keeps accumulating. REPLAY owns
    // its own scrub clock (replayMode), so the live-follow toggle is bypassed there.
    const isRunning = s.session_status === "running" ||
      (S.ACTIVE_TAB === "rl" && !!s.rollout_intervention_active);
    if (!LIVE.replayMode) {
      if (isRunning && !LIVE.following) { LIVE.following = true; updateScrub(); }
      else if (!isRunning && LIVE.following) { LIVE.following = false; updateScrub(); }
    }
    // telemetry
    $("t-tx").textContent = s.transport_type || "—";
    $("t-tx-dot").className = dotClass(s.transport_connected ? "ok" : "idle");
    // Policy link is only meaningful when inference is actually used (a strategy is
    // selected, or the EVAL tab is open). REPLAY/MANUAL/COLLECT never hit the policy
    // server, so the chip stays hidden there instead of showing a misleading DOWN.
    const policyRelevant = !!s.selected_strategy || ["eval", "rl"].includes(S.ACTIVE_TAB);
    const gbPolicy = $("gb-policy");
    if (gbPolicy) {
      gbPolicy.style.display = policyRelevant ? "" : "none";
      gbPolicy.textContent = "policy " + (s.policy_connected ? "LINKED" : "DOWN");
      gbPolicy.classList.toggle("err", policyRelevant && !s.policy_connected);
    }
    const st = s.session_status || "unset";
    $("t-state").textContent = st.toUpperCase();
    $("t-state-dot").className = dotClass(st === "running" ? "busy" : (st === "ready" ? "ok" : "idle"));
    $("t-infer").textContent = (s.last_infer_ms || 0) + "ms";
    $("t-step").textContent = s.step_index || 0;
    $("t-elapsed").textContent = ((s.run_elapsed_ms || 0) / 1000).toFixed(1) + "s";
    $("t-image-hz").textContent = formatImageHz(s.image_min_hz);

    // active selections
    mark("prompt-list", "prompt", s.selected_task);
    if (collectTask == null && s.selected_collect_task) {
      collectTask = s.selected_collect_task;
      collectSet = s.selected_collect_set || null;
      collectTaskIndex = Number.isInteger(s.selected_collect_task_index)
        ? s.selected_collect_task_index
        : null;
    }
    if (collectTask == null) {
      const defaultSet = collectTaskSets()[0];
      if (defaultSet && defaultSet.tasks.length) {
        collectSet = defaultSet.name;
        collectTask = defaultSet.tasks[0].prompt;
        collectTaskIndex = 0;
      }
    }
    syncCollectTaskNavigation();
    if (S.ACTIVE_TAB === "replay" || S.ACTIVE_TAB === "eval" || s.replay_loaded || S.CFG.is_replay) {
      const input = $("replay-episode-input");
      if (document.activeElement !== input && input.value === "" && s.replay_loaded) {
        input.value = String(s.replay_episode_id || 0);
      }
      if (s.replay_loaded) {
        $("replay-episode-task").textContent =
          `episode ${s.replay_episode_id} · ${s.replay_task || "∅ no task"}`;
      } else if (S.CFG.is_replay && s.current_episode != null) {
        if (document.activeElement !== input && input.value === "") input.value = String(s.current_episode);
        $("replay-episode-task").textContent =
        `episode ${s.current_episode} · ${s.selected_task || "∅ no task"}`;
      }
      const fpsInput = $("replay-tune-fps");
      if (document.activeElement !== fpsInput && s.replay_fps) {
        fpsInput.value = String(s.replay_fps);
      }
      maybeSyncReplayPlayer(s);
    }
    // default the mode highlight to SIM until the operator picks another
    const modeMark = debugModePending?.mode || ((!s.cli_mode || s.cli_mode === "select") ? "sim" : uiMode(s.cli_mode));
    mark("mode-list", "mode", modeMark);
    mark("replay-mode-list", "mode", modeMark);
    mark("strategy-list", "strategy", s.selected_strategy);
    syncHilInterventionEnabled(s);
    updateGuide();

    // canvas readout
    {
      $("readout").style.display = "block";
      $("r-step").textContent = s.step_index || 0;
      $("r-chunk").textContent = s.chunk_index || 0;
    }

    const m = uiMode(s.cli_mode);
    // send gating (real-robot MANUAL tab)
    if (m === "manual") {
      // The REAL link is only as real as the backend's live-transport flag. Reflect
      // it whenever the operator has asked to connect, so a dead/absent robot shows
      // "waiting" instead of a fake LIVE and SEND TO REAL stays locked.
      if (S.ACTIVE_TAB === "manual") {
        const live = !!s.transport_connected;
        if (live !== S.realConnected) { S.realConnected = live; renderManualConn(); }
        syncManualDispatchState(s);
      }
      renderManualTarget(s.manual_qpos);
    }

    applyRunControlStatus(RUN_CONTROLS.debug, s);
    applyRunControlStatus(RUN_CONTROLS.replay, s);

    const nextEp = $("replay-b-episode-next");
    if (nextEp) {
      const total = s.replay_n_episodes || 0;
      nextEp.disabled = !(s.replay_loaded && total > 0 && (s.replay_episode_id || 0) + 1 < total);
    }

    $("err").textContent = s.last_error || "";
    $("replay-err").textContent = s.last_error || "";
    renderCollect();
    renderRolloutSave();
    applyEvalStatus(s);
    syncDebugModelSelection(s);
    syncDebugComposer(s);
    applyLocalHistoryStatus(s);
  }

function uiMode(m) { return m === "debug_sim_real" ? "step" : m; }

// Map each selector list to the header chip that mirrors its current value.
const SEL_CHIP = {
    "prompt-list": "prompt-chip",
    "mode-list": "mode-chip",
    "replay-mode-list": "replay-mode-chip",
    "strategy-list": "strategy-chip",
  };

// Read the human label off a .seg: the text-bearing span that is neither the
// 2-digit index (.mk) nor a trailing rate badge (.epb-rate).
function segLabel(seg) {
    const spans = [...seg.querySelectorAll("span")]
      .filter((s) => !s.classList.contains("mk") && !s.classList.contains("epb-rate"));
    return (spans.length ? spans[spans.length - 1] : seg).textContent.trim();
}

// Mirror the active selection of `listId` into its header chip (show only when set).
function syncChip(listId) {
    const host = $(listId);
    let label = "";
    if (host && host.tagName === "SELECT") {
      const opt = host.selectedOptions && host.selectedOptions[0];
      label = opt && opt.value ? (opt.dataset.label || opt.textContent).trim() : "";
      host.classList.toggle("has-value", !!label);
    } else {
      const seg = document.querySelector(`#${listId} .seg.active`);
      label = seg ? segLabel(seg) : "";
    }
    if (listId === "strategy-list" && host) {
      host.title = label ? "Strategy: " + label : "Choose a strategy";
    }
    if (listId === "mode-list" && $("debug-mode-label")) {
      const summary = $("debug-mode-label");
      const modeLabel = label || "Ask for approval";
      summary.setAttribute("aria-label", modeLabel);
      summary.setAttribute("title", modeLabel);
      summary.innerHTML = `<svg class="debug-permission-shield" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 4.5 6v5.5c0 4.4 3 7.6 7.5 9.5 4.5-1.9 7.5-5.1 7.5-9.5V6L12 3Z"/><path d="${host.querySelector('.seg.active')?.dataset.mode === "real" ? 'm13 7-4 6h4l-2 4' : 'm8.5 12 2.3 2.3 4.7-4.6'}"/></svg><svg class="debug-menu-chevron" width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="m4 6 4 4 4-4"/></svg>`;
    }
    const chip = $(SEL_CHIP[listId]);
    if (!chip) return;
    let v = chip.querySelector(".v");
    if (!v) { v = document.createElement("span"); v.className = "v"; chip.appendChild(v); }
    v.textContent = label;
    chip.title = label;
    chip.classList.toggle("set", !!label);
  }

function mark(listId, attr, val) {
    const host = $(listId);
    if (host && host.tagName === "SELECT") {
      if (listId === "prompt-list") {
        host.querySelectorAll("option[data-custom]").forEach((option) => option.remove());
        if (val && !Array.from(host.options).some((option) => option.value === val)) {
          const option = document.createElement("option");
          option.value = val;
          option.textContent = "CUSTOM · " + val;
          option.dataset.custom = "1";
          host.appendChild(option);
        }
        document.querySelectorAll("#debug-prompt-presets button").forEach((button) => {
          const input = $("debug-prompt-input");
          const selected = button.dataset.prompt === (input && input.dataset.dirty === "1" ? input.value : val);
          button.classList.toggle("active", selected);
          button.setAttribute("aria-pressed", String(selected));
        });
        const input = $("debug-prompt-input");
        if (input && document.activeElement !== input && input.dataset.dirty !== "1") input.value = val || "";
      }
      host.value = val || "";
      syncChip(listId);
      return;
    }
    const items = document.querySelectorAll(`#${listId} [data-${attr}]`);
    items.forEach((b, i) => {
      const on = b.dataset[attr] === val;
      b.classList.toggle("active", on);
      // slide the segmented-control thumb to the active cell
      if (on && host && host.classList.contains("row-2")) {
        host.style.setProperty("--mode-i", i);
      }
    });
    syncChip(listId);
  }

function setPanel(id, st) { const p = $(id); if (p) p.dataset.st = st; }

const WORKFLOW_PANELS = {
    debug: {
      prompt: "panel-prompt", config: "panel-config", setup: "panel-setup", control: "panel-control",
      setupMsg: "auto-setup-msg", pause: "b-setup-pause", resume: "b-setup-resume", retry: "b-setup-retry",
    },
    replay: {
      prompt: "replay-panel-episode", config: "replay-panel-config", setup: "replay-panel-config", control: "replay-panel-control",
      setupMsg: "replay-auto-setup-msg", pause: "b-replay-setup-pause", resume: "b-replay-setup-resume", retry: "b-replay-setup-retry",
    },
  };

function activeWorkflowPanels() {
    return S.ACTIVE_TAB === "replay" ? WORKFLOW_PANELS.replay : WORKFLOW_PANELS.debug;
  }

let _prevSetupDone = false;

function retrySetup() { S._setupFired = true; apiPost("/api/setup"); }

function pauseSetup() {
    if (S.ACTIVE_TAB === "debug") {
      debugPausedIntent = debugIntent;
      debugIntent = null;
      debugPausedReset = !debugPausedIntent &&
        (/reset/i.test(S.STATUS.setup_stage || "") || S.STATUS.web_phase === "resetting");
    }
    S._setupPaused = true;
    S._setupFired = true;  // block auto-restart until RESUME
    apiPost("/api/halt");
    renderSetupCtl();
  }

function resumeSetup() {
    S._setupPaused = false;
    S._setupFired = false;  // re-arm so auto-setup fires again
    if (S.ACTIVE_TAB === "debug") {
      if (debugPausedIntent) debugIntent = { ...debugPausedIntent, started: Date.now() };
      debugPausedIntent = null;
      if (debugPausedReset) { debugPausedReset = false; apiPost("/api/reset"); }
      updateGuide();
    }
    renderSetupCtl();
  }

function renderSetupCtl() {
    const s = S.STATUS || {};
    const ids = activeWorkflowPanels();
    const inFlight = !!s.setup_stage;
    const done = !!s.is_setup_done;
    const errored = $(ids.setup).dataset.st === "error";
    const pauseBtn = $(ids.pause);
    const resumeBtn = $(ids.resume);
    const retryBtn = $(ids.retry);
    if (pauseBtn) pauseBtn.style.display = (S.ACTIVE_TAB !== "debug" && inFlight && !done && !S._setupPaused && !errored) ? "" : "none";
    if (resumeBtn) resumeBtn.style.display = (S.ACTIVE_TAB !== "debug" && S._setupPaused && !done) ? "" : "none";
    if (retryBtn) retryBtn.style.display = (errored && !S._setupPaused) ? "" : "none";
  }

const TELEOP_CLIENT_LABELS = { vr_webxr: "VR" };

const SETUP_STAGE_KEYS = {
  "waiting for joint feedback": "setup.waitingFeedback",
  "publishing reset trajectory": "setup.publishingReset",
  "moving to trajectory start": "setup.movingTrajectory",
  "rewinding episode": "setup.rewindingEpisode",
  "resetting to home position": "setup.resettingHome",
  "validating policy (inference)": "setup.validatingPolicy",
  "moving to init pose": "setup.movingInit",
};

function localizeSetupStage(stage) {
  const value = String(stage || "");
  const warmup = value.match(/^warming up (.+)$/i);
  if (warmup) return t("setup.warmingUp", {progress: warmup[1]});
  const key = SETUP_STAGE_KEYS[value.toLowerCase()];
  return key ? t(key) : value.toUpperCase();
}

function collectInputSourceSuffix(status) {
    const teleopCfg = S.CFG && S.CFG.collection && S.CFG.collection.teleop;
    if (!teleopCfg || teleopCfg.control_source !== "client" || !teleopCfg.client_type) return "";
    const label = TELEOP_CLIENT_LABELS[teleopCfg.client_type] || t("teleop.input");
    const teleop = status && status.teleop;
    // Keep transport health separate from execution faults. An IK rejection can
    // stop one robot tick while the VR socket and input stream remain healthy.
    const sourceFaulted = !!(teleop && teleop.source_error);
    const state = sourceFaulted ? "ERROR" : (teleop && teleop.connected ? "LINKED" : "DOWN");
    const stateClass = state === "LINKED" ? "linked" : (state === "DOWN" ? "down" : "error");
    const stateKey = state === "LINKED" ? "teleop.vr.linked" :
      (state === "DOWN" ? "teleop.vr.down" : "teleop.vr.error");
    let suffix = ` | <span class="vr-input-status ${stateClass}">${teleopCfg.client_type === "vr_webxr" ? t(stateKey) : `${label} ${state}`}</span>`;
    if (teleopCfg.client_type === "vr_webxr") {
      const groups = (S.CFG.collection.controls || {}).groups || [];
      const authorized = new Set((teleop && teleop.authorized_groups) || []);
      const engaged = new Set((teleop && teleop.engaged_groups) || []);
      ["left", "right"].forEach((hand) => {
        const group = groups.find((item) => item.control === `${hand}.grip`);
        const available = state === "LINKED" && !!group;
        // A closed MOTION gate and an open-but-not-yet-gripped one are different
        // states: only the second one is waiting on the operator, not on hardware.
        const gripping = !!group && (authorized.has(group.id) || engaged.has(group.id));
        const enabled = available && S.collectArmEnabled && gripping;
        const armState = !available ? "UNAVAILABLE"
          : !S.collectArmEnabled ? "OFF"
            : gripping ? "ENABLED" : "AWAITING";
        const armKey = `teleop.arm.${hand}.${armState.toLowerCase()}`;
        suffix += ` | <span class="vr-input-status ${enabled ? "linked" : "down"}">${t(armKey)}</span>`;
      });
    }
    return suffix;
  }

function autoSetup(ready, done, errored) {
    const msg = $(activeWorkflowPanels().setupMsg);
    const stage = (S.STATUS && S.STATUS.setup_stage) ? String(S.STATUS.setup_stage) : "";
    const panel = $(activeWorkflowPanels().setup);
    if (S.ACTIVE_TAB === "debug") {
      panel.hidden = !stage && !S._setupPaused && !errored && !S.STATUS.last_error;
      panel.dataset.paused = S._setupPaused ? "1" : "0";
    }
    if (_prevSetupDone && !done) S._setupFired = false;
    _prevSetupDone = done;
    renderSetupCtl();
    if (S._setupPaused) { if (msg) msg.textContent = t("guide.paused"); return; }
    if (done) { S._setupFired = true; if (msg) msg.textContent = t("guide.robotReady"); return; }
    if (errored) {
      // Failed: stop spinning, surface the error (full text shows in #err); RETRY button offers a re-run.
      if (msg) msg.textContent = t("guide.setupFailed");
      return;
    }
    if (stage) { if (msg) msg.textContent = t("guide.autoStage", {stage: localizeSetupStage(stage)}); return; }
    if (!ready) {
      S._setupFired = false;
      if (msg) msg.textContent = S.ACTIVE_TAB !== "debug" ? t("guide.awaitingConfig") :
        !S.STATUS.cli_mode || S.STATUS.cli_mode === "select" ? t("guide.selectMode") :
        !S.STATUS.selected_strategy ? t("guide.selectStrategy") : "";
      return;
    }
    if (!S._setupFired) { S._setupFired = true; apiPost("/api/setup"); }
    // Show the live setup sub-stage (connecting / resetting / warming up…) so the
    // user can see what setup is doing instead of an opaque spinner.
    if (msg) msg.textContent = stage
      ? t("guide.autoStage", {stage: localizeSetupStage(stage)})
      : t("guide.preparing");
  }

function updateGuide() {
    if (!S.CFG) return;
    const s = S.STATUS || {};
    // The replay status line lives in the banner; only show it on the REPLAY tab.
    const epTask = $("replay-episode-task");
    if (epTask) epTask.style.display = S.ACTIVE_TAB === "replay" ? "" : "none";
    const collectStatus = $("collect-replay-status");
    const collectReplayActive = S.reviewKind === "collect" && LIVE.replayOwner === "collect";
    const showCollectStatus = S.ACTIVE_TAB === "collect" &&
      (S.collectReplayEpisode != null || collectReplayActive);
    if (collectStatus) collectStatus.style.display = showCollectStatus ? "" : "none";
    // The manual connection status also lives in the banner; renderManualConn shows
    // it on the MANUAL tab, so hide it everywhere else.
    const mConn = $("manual-conn");
    if (mConn && S.ACTIVE_TAB !== "manual") mConn.style.display = "none";
    if (S.ACTIVE_TAB === "dashboard") return;
    if (S.ACTIVE_TAB === "rl") {
      const hasTask = !!$("rl-task-list").value;
      const hasPolicy = !!$("rl-policy-list").value;
      const setup = !!s.is_setup_done && !!s.policy_connected;
      const running = s.session_status === "running";
      const intervention = !!s.rollout_intervention_active;
      const rolloutHistory = S.episodeHistory && S.episodeHistory.rollout;
      const saved = Number(s.rollout && s.rollout.completed_episodes || 0) > 0 ||
        !!(rolloutHistory && rolloutHistory.loaded && rolloutHistory.episodes.length);
      setPanel("rl-panel-task", hasTask ? "done" : "active");
      setPanel("rl-panel-models", hasPolicy ? "done" : (hasTask ? "active" : "pending"));
      setPanel("rl-panel-data", "done");
      setPanel("rl-panel-setup", s.last_error && !setup ? "error" : (setup ? "done" : (hasTask && hasPolicy ? "active" : "pending")));
      setPanel("rl-panel-rollout", setup ? (running || intervention ? "active" : "done") : "pending");
      setPanel("rl-panel-saved", saved ? "done" : (setup ? "active" : "pending"));
      setPanel("rl-panel-gripper", setup ? "done" : "pending");
      const bar = $("guidebar");
      if (bar) bar.classList.toggle("done", saved && !running && !intervention);
      const guideStep = !hasTask || !hasPolicy ? 1 : (!setup ? 2 : (running || intervention ? 4 : 3));
      $("gb-step").textContent = t("guide.step", {step: guideStep});
      if (!hasTask || !hasPolicy) {
        $("gb-msg").innerHTML = t("guide.rlSelect");
        $("gb-hint").textContent = t("guide.rlCriticHint");
      } else if (!setup) {
        $("gb-msg").innerHTML = s.setup_stage
          ? t("guide.rlSetup", {stage: String(s.setup_stage).toUpperCase()})
          : t("guide.rlAutoSetup");
        $("gb-hint").textContent = s.last_error || t("guide.rlCriticOptional");
      } else if (intervention) {
        $("gb-msg").innerHTML = t("guide.rlHilRecording");
        $("gb-hint").textContent = t("guide.rlHilHint");
      } else if (running) {
        $("gb-msg").innerHTML = t("guide.rlRunning");
        $("gb-hint").textContent = t("guide.rlLiveHint");
      } else {
        $("gb-msg").innerHTML = saved ? t("guide.rlSavedReady") : t("guide.rlReadyRun");
        $("gb-hint").textContent = t("guide.rlReplayHint");
      }
      return;
    }
    if (S.ACTIVE_TAB === "collect") {
      const collect = s.collect || {};
      const enabled = collectEnabled();
      const collecting = !!collect.collecting;
      const hasPrompt = !!collectTaskValue();
      const activeQueue = (collect.queue || []).filter(
        (item) => item.status === "queued" || item.status === "saving"
      );
      let message = "";
      let hint = "";
      const done = enabled && hasPrompt && S.collectArmEnabled &&
        !collecting && activeQueue.length === 0;
      const bar = $("guidebar");
      if (bar) bar.classList.toggle("done", done);
      if ($("gb-step")) $("gb-step").textContent = collectReplayActive ? t("collect.qc") : t("tabs.collect");
      if (!enabled) {
        message = t("collect.guide.disabled");
        hint = t("collect.guide.enable");
      } else if (!hasPrompt) {
        message = t("collect.guide.selectTask");
        hint = t("collect.guide.chooseTask");
      } else if (!S.collectArmEnabled) {
        message = t("collect.guide.motionLocked");
        hint = t("collect.guide.switchArm");
      } else if (collecting) {
        message = t("collect.guide.recording", {frames: collect.current_episode_frames || 0});
        hint = t("collect.guide.recordingHint");
      } else if (activeQueue.length) {
        message = t("collect.guide.converting", {count: activeQueue.length});
        hint = t("collect.guide.convertingHint");
      } else {
        message = t("collect.guide.ready");
        hint = t("collect.guide.readyHint");
      }
      if ($("gb-msg")) $("gb-msg").innerHTML = message + collectInputSourceSuffix(s);
      if ($("gb-hint")) $("gb-hint").textContent = hint;
      return;
    }
    const isReplay = S.ACTIVE_TAB === "replay";
    const isManual = S.ACTIVE_TAB === "manual" || uiMode(s.cli_mode) === "manual";
    const hasPrompt = isReplay
      ? !!(s.replay_loaded || (S.CFG.is_replay && s.current_episode != null))
      : !!s.selected_task;
    // SIM is the default run mode, so replay always has a mode even before the
    // backend echoes the auto-select — otherwise the merged CONFIG&SETUP card stays
    // "pending" and dims its own MODE buttons into an unclickable deadlock. This is a
    // VISUAL default only; setup must wait for the backend to actually hold a mode
    // (hasRealMode), or it fires /api/setup while cli_mode is still "select" and the
    // backend rejects it — leaving the spinner stuck on "AUTO · PREPARING ROBOT…".
    const hasRealMode = !!s.cli_mode && s.cli_mode !== "select";
    const hasMode = hasRealMode
      || (isReplay && !!(S.CFG.modes && S.CFG.modes.includes("sim")));
    // Replay/manual need no inference strategy.
    const hasStrategy = isReplay || isManual || !!s.selected_strategy;
    const hasConfig = hasMode && hasStrategy;
    const setupDone = !!s.is_setup_done;
    const running = s.session_status === "running";

    // Manual mode is a free-drive console: no prompt / strategy / setup. Once the
    // mode is picked the control panel is live immediately.
    if (isManual) {
      const ids = activeWorkflowPanels();
      setPanel(ids.prompt, "done");
      setPanel(ids.config, "done");
      setPanel(ids.setup, "done");
      setPanel(ids.control, "active");
      const bar = $("guidebar");
      if (bar) bar.classList.toggle("done", !!s.transport_connected);
      if ($("gb-step")) $("gb-step").textContent = t("guide.device");
      if ($("gb-msg")) $("gb-msg").textContent = s.transport_connected ? t("guide.robotConnected") : t("guide.robotDisconnected");
      if ($("gb-hint")) $("gb-hint").textContent = s.collection_teleop_armed || s.manual_publish_active ? t("guide.controlEnabled") : t("guide.controlLocked");
      return;
    }

    // per-panel state: done / active (current step) / pending (locked)
    const ids = activeWorkflowPanels();
    setPanel(ids.prompt, hasPrompt ? "done" : "active");
    // The composer sends the prompt only after mode and strategy are chosen.
    const canChooseConfig = S.ACTIVE_TAB === "debug" || hasPrompt;
    setPanel(ids.config, hasConfig ? "done" : (canChooseConfig ? "active" : "pending"));
    // A setup error (server unreachable) shows as a distinct failed state so the
    // spinner stops and RETRY is offered, instead of spinning forever.
    const setupErrored = !setupDone && hasPrompt && hasConfig && !!s.last_error;
    setPanel(ids.setup, setupDone ? "done" : (setupErrored ? "error" : (hasPrompt && hasConfig ? "active" : "pending")));
    setPanel(ids.control, setupDone ? "active" : "pending");

    // SETUP runs itself: once prompt+config are ready, fire it once and reflect
    // progress through the spinner/bar instead of asking the user to click.
    // Self-heal: a freshly loaded replay can have the backend mode still on "select"
    // (the tab_switch soft-reset clears it). Push the default SIM so the mode settles
    // and auto-setup can proceed, instead of sitting on "AWAITING CONFIG…" forever.
    if (isReplay && hasPrompt && !hasRealMode && hasMode && !S._replayModePushed) {
      S._replayModePushed = true;
      apiPost("/api/select_mode", { mode: "sim" });
    }
    if (hasRealMode) S._replayModePushed = false;
    const debugSendReady = S.ACTIVE_TAB !== "debug" || (debugIntent && debugIntent.selected &&
      Number(s.model_index ?? 0) === debugIntent.model && s.selected_task === debugIntent.task && uiMode(s.cli_mode) === debugIntent.mode && s.selected_strategy === debugIntent.strategy);
    autoSetup(hasPrompt && hasRealMode && hasStrategy && !!debugSendReady, setupDone, setupErrored);

    // top guide bar message for the current step
    const setupStage = s.setup_stage ? String(s.setup_stage) : "";
    let step = 1, msg = isReplay ? t("guide.selectEpisodeStep") : t("guide.selectTaskStep"), hint = t("guide.follow");
    let done = false;
    if (!hasPrompt) { step = 1; msg = isReplay ? t("guide.selectEpisodeStep") : t("guide.selectTaskStep"); }
    else if (!hasMode) { step = 2; msg = t("guide.selectMode"); }
    else if (!hasStrategy) { step = 2; msg = t("guide.selectStrategy"); }
    else if (setupErrored) { step = 3; msg = t("guide.setupFailedStep"); hint = t("guide.setupFailedHint"); }
    else if (!setupDone) {
      // Surface the live setup sub-stage (resetting / validating policy / warming up…)
      // straight in the banner so the operator sees what setup is doing, not an opaque spinner.
      step = 3;
      msg = setupStage
        ? t("guide.setupStage", {stage: localizeSetupStage(setupStage)})
        : t("guide.preparingStep");
      hint = t("guide.autoSetupHint");
    }
    else if (!running) { step = 4; msg = t("guide.readyRun"); hint = t("guide.readyRunHint"); done = true; }
    else { step = 4; msg = t("guide.running"); hint = t("guide.runningHint"); done = true; }

    if (S.ACTIVE_TAB === "debug") {
      hint = "";
      if (!hasPrompt) msg = "Enter a prompt";
      else if (!hasStrategy) msg = "Choose a strategy";
      else if (s.pending_chunk != null) msg = "Preview ready · approve to execute";
      else if (!debugIntent && !setupDone && !setupErrored) msg = "Ready to send";
    }
    const bar = $("guidebar");
    if (bar) bar.classList.toggle("done", done);
    if ($("gb-step")) $("gb-step").textContent = t("guide.step", {step});
    if ($("gb-msg")) $("gb-msg").innerHTML = msg;
    if ($("gb-hint")) $("gb-hint").textContent = hint;
  }

// ===== config =====

let collectTask = null;

let collectSet = null;

let collectTaskIndex = null;

let replayDefaultKeys = {};

let replayActionCandidates = [];

let replayInspectedDir = "";

function renderPromptButtons(listId) {
    const host = $(listId);
    if (!host) return;
    host.innerHTML = "";
    if (host.tagName === "SELECT") {
      setCommandMetadata(host, "web:switch_task:{task}", true);
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.disabled = true;
      placeholder.textContent = "SELECT TASK";
      host.appendChild(placeholder);
      S.CFG.tasks.forEach((p, i) => {
        const opt = document.createElement("option");
        opt.value = p;
        opt.dataset.label = p || "∅ empty";
        opt.textContent = `${String(i + 1).padStart(2, "0")} ${p || "∅ empty"}`;
        host.appendChild(opt);
      });
      if (listId === "prompt-list" && $("debug-prompt-presets")) {
        const presets = $("debug-prompt-presets");
        presets.replaceChildren();
        S.CFG.tasks.forEach((task) => {
          const button = document.createElement("button");
          button.type = "button";
          button.className = "debug-preset";
          button.textContent = task || "∅ empty";
          button.dataset.prompt = task;
          button.onclick = () => {
            if (debugIntent || debugDispatch || debugRequestBusy || S.STATUS.pending_chunk != null) return;
            const input = $("debug-prompt-input");
            input.value = task;
            input.dataset.dirty = "1";
            presets.closest("details").open = false;
            input.focus();
            presets.querySelectorAll("button").forEach((preset) => {
              const selected = preset === button;
              preset.classList.toggle("active", selected);
              preset.setAttribute("aria-pressed", String(selected));
            });
            debugPromptError("");
          };
          presets.appendChild(button);
        });
      }
      host.onchange = () => {
        const task = host.value;
        if (listId === "prompt-list" && $("debug-prompt-input")) {
          $("debug-prompt-input").value = task;
          $("debug-prompt-input").dataset.dirty = "";
        }
        mark(listId, "prompt", task);
        S.STATUS.selected_task = task;
        apiPost("/api/select_task", { task });
        updateGuide();
      };
      mark(listId, "prompt", S.STATUS && S.STATUS.selected_task);
      return;
    }
    S.CFG.tasks.forEach((p, i) => {
      const b = document.createElement("button");
      b.className = "seg";
      b.dataset.prompt = p;
      setCommandMetadata(b, "web:switch_task:{task}", true);
      b.innerHTML = `<span class="mk">${String(i + 1).padStart(2, "0")}</span><span>${p || "∅ empty"}</span>`;
      b.onclick = () => {
        mark(listId, "prompt", p);
        S.STATUS.selected_task = p;
        apiPost("/api/select_task", { task: p });
        updateGuide();
      };
      host.appendChild(b);
    });
  }

function collectTaskValue() {
    return collectTask || "";
  }

function collectSetValue() {
    return collectSet || "";
  }

function selectCollectSet(setName) {
    const set = collectTaskSets().find((item) => item.name === setName);
    if (!set) return false;
    collectSet = set.name;
    collectTask = set.tasks[0].prompt;
    collectTaskIndex = 0;
    syncCollectTaskNavigation();
    return true;
  }

function collectTaskIndexValue() {
    return Number.isInteger(collectTaskIndex) ? collectTaskIndex : null;
  }

function collectTaskSets() {
    const sets = Object.entries((S.CFG && S.CFG.collect_tasks) || {}).map(
      ([name, entries], sourceIndex) => {
        const tasks = (Array.isArray(entries) ? entries : [])
          .filter((entry) => Array.isArray(entry) && entry.length === 2)
          .map(([prompt, target]) => ({ prompt: String(prompt), target: Number(target) }));
        return {
          name, tasks, prompts: tasks.map((task) => task.prompt), sourceIndex,
        };
      }
    ).filter((entry) => entry.prompts.length);
    return orderCollectTaskSets(sets);
  }

function collectTaskPlan(prompt) {
    return ((S.SCENE_PLAN && S.SCENE_PLAN.tasks) || []).find(
      (task) => (task.runtime_prompt || task.prompt_en) === prompt
    ) || null;
  }

function collectSetSceneIds(set) {
    const sceneIds = [];
    (set.tasks || []).forEach((task) => {
      const plan = collectTaskPlan(task.prompt);
      (plan ? plan.scene_ids : []).forEach((sceneId) => {
        if (!sceneIds.includes(sceneId)) sceneIds.push(sceneId);
      });
    });
    const encoded = String(set.name || "").match(/(?:^|_)scene[_-]?([0-9]+)/i);
    if (!sceneIds.length && encoded) sceneIds.push(`SC-${encoded[1].padStart(3, "0")}`);
    return sceneIds;
  }

function collectSceneSortKey(sceneId) {
    const value = String(sceneId || "");
    const number = value.match(/(\d+)(?!.*\d)/);
    return [value.replace(/\d+/g, "").toUpperCase(), number ? Number(number[1]) : Number.MAX_SAFE_INTEGER, value];
  }

function compareCollectSceneIds(left, right) {
    const leftKey = collectSceneSortKey(left);
    const rightKey = collectSceneSortKey(right);
    return leftKey[0].localeCompare(rightKey[0]) || leftKey[1] - rightKey[1] ||
      leftKey[2].localeCompare(rightKey[2]);
  }

function collectSceneDistance(left, right) {
    if (!left || !right) return 0;
    const leftKey = collectSceneSortKey(left);
    const rightKey = collectSceneSortKey(right);
    if (leftKey[0] !== rightKey[0]) return 1000000;
    return Math.abs(leftKey[1] - rightKey[1]);
  }

function orderCollectTaskSets(sets) {
    const remaining = sets.map((set) => ({ ...set, sceneIds: collectSetSceneIds(set) }));
    const ordered = [];
    let previousScene = "";
    while (remaining.length) {
      remaining.sort((left, right) => {
        const leftScene = left.sceneIds[0] || "";
        const rightScene = right.sceneIds[0] || "";
        return (previousScene ? collectSceneDistance(previousScene, leftScene) : 0) -
          (previousScene ? collectSceneDistance(previousScene, rightScene) : 0) ||
          compareCollectSceneIds(leftScene, rightScene) || left.sourceIndex - right.sourceIndex;
      });
      const next = remaining.shift();
      ordered.push(next);
      previousScene = next.sceneIds[next.sceneIds.length - 1] || previousScene;
    }
    return ordered;
  }

function applyCollectTaskSelection(prompt, setName, taskIndex, preferredSceneId = "") {
    const sets = collectTaskSets();
    const selectedSet = sets.find((set) => set.name === setName);
    const selectedTask = selectedSet && selectedSet.tasks[taskIndex];
    if (!selectedTask || selectedTask.prompt !== prompt) return false;
    collectTask = prompt;
    collectSet = setName;
    collectTaskIndex = taskIndex;
    S.STATUS.selected_collect_task = prompt;
    S.STATUS.selected_collect_set = setName;
    S.STATUS.selected_collect_task_index = taskIndex;
    const linked = collectTaskPlan(prompt);
    if (linked) {
      const sceneIndex = preferredSceneId ? linked.scene_ids.indexOf(preferredSceneId) : -1;
      S.scenePlanTaskId = linked.task_id;
      S.scenePlanSceneIndex = sceneIndex >= 0 ? sceneIndex : 0;
      S.scenePlanSceneId = linked.scene_ids[S.scenePlanSceneIndex] || "";
      S.scenePlanRoundIndex = 0;
      S.scenePlanTaskPromptKey = prompt;
    }
    return true;
  }

function stepCollectSet(delta) {
    const sets = collectTaskSets();
    const setIndex = sets.findIndex((set) => set.name === collectSet);
    const nextIndex = (setIndex < 0 ? 0 : setIndex) + delta;
    if (nextIndex < 0 || nextIndex >= sets.length) return;
    selectCollectionDataset(sets[nextIndex].name);
}

function syncCollectTaskNavigation() {
    const sets = collectTaskSets();
    const setIndex = sets.findIndex((set) => set.name === collectSet);
    const currentSet = setIndex >= 0 ? sets[setIndex] : null;
    const collecting = !!(S.STATUS.collect && S.STATUS.collect.collecting);
    const locked = collecting || S.collectTaskSelectionPending;
    const setSelect = $("collect-set-list");
    if (setSelect) setSelect.value = currentSet ? currentSet.name : "";
    const controls = {
      "b-collect-prev-set": setIndex <= 0,
      "b-collect-next-set": setIndex < 0 || setIndex >= sets.length - 1,
    };
    Object.entries(controls).forEach(([id, atBoundary]) => {
      const button = $(id);
      if (button) button.disabled = locked || atBoundary;
    });
    if (setSelect) setSelect.disabled = locked || !sets.length;
  }

function renderCollectTaskButtons() {
    const setHost = $("collect-set-list");
    if (!setHost) return;
    setHost.innerHTML = "";
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.disabled = true;
    placeholder.textContent = t("collect.selectSet");
    setHost.appendChild(placeholder);
    collectTaskSets().forEach((set) => {
      const option = document.createElement("option");
      option.value = set.name;
      option.textContent = set.name;
      setHost.appendChild(option);
    });
    setHost.onchange = () => {
      const selected = collectTaskSets().find((set) => set.name === setHost.value);
      if (selected) selectCollectionDataset(selected.name);
    };
    $("b-collect-prev-set").onclick = () => stepCollectSet(-1);
    $("b-collect-next-set").onclick = () => stepCollectSet(1);
    syncCollectTaskNavigation();
  }

function renderModeButtons(listId) {
    const host = $(listId);
    if (!host) return;
    host.innerHTML = "";
    const MODE_LABEL = { real: "REAL", sim: "SIM", step: "Approve", manual: "MANUAL" };
    const debugModes = listId === "mode-list";
    const labels = debugModes ? { real: "Full access", step: "Ask for approval" } : MODE_LABEL;
    const modes = S.CFG.modes.filter((m) => debugModes ? ["real", "step"].includes(m) : m !== "manual");
    setCommandMetadata(host, "web:select_mode:{mode}", true);
    host.style.setProperty("--mode-n", modes.length);
    modes.forEach((m) => {
      const b = document.createElement("button");
      b.className = "seg";
      b.type = "button";
      b.dataset.mode = m;
      b.setAttribute("aria-label", labels[m] || m);
      setCommandMetadata(b, "web:select_mode:{mode}", true);
      b.innerHTML = `<span>${labels[m] || m}</span>`;
      b.onclick = () => {
        const menu = host.closest("details");
        if (menu) menu.open = false;
        if (debugModes) { void changeDebugMode(m); return; }
        cancelDebugIntent();
        mark(listId, "mode", m);
        S.STATUS.cli_mode = m;
        apiPost("/api/select_mode", { mode: m });
        updateGuide();
      };
      host.appendChild(b);
    });
    const current = uiMode((S.STATUS || {}).cli_mode);
    const fallback = debugModes ? (modes.includes("step") ? "step" : modes[0]) : (modes.includes("sim") ? "sim" : modes[0]);
    mark(listId, "mode", modes.includes(current) ? current : fallback);
  }

const GRIP_STATE = {};

let GRIP_FORCE = false;

function gripperStateFromValue(control, value) {
    const current = Number(value);
    const openValue = Number(control.open_value);
    const closeValue = Number(control.close_value);
    if (![current, openValue, closeValue].every(Number.isFinite)) return null;
    return Math.abs(current - openValue) <= Math.abs(current - closeValue) ? "open" : "close";
  }

function syncGripperState(qpos) {
    if (!Array.isArray(qpos)) return;
    const controls = (S.CFG && S.CFG.gripper_controls) || [];
    let changed = false;
    controls.forEach((control) => {
      const state = gripperStateFromValue(control, qpos[control.qpos_index]);
      if (state && GRIP_STATE[control.side] !== state) {
        GRIP_STATE[control.side] = state;
        changed = true;
      }
    });
    if (changed) syncGripperCaps();
  }

function buildGripperCaps(host) {
    if (!host) return;
    host.innerHTML = "";
    const controls = (S.CFG && S.CFG.gripper_controls) || [];
    if (!controls.length) return;
    const caps = document.createElement("div");
    caps.className = "grip-caps";
    if (controls.length === 1) caps.style.gridTemplateColumns = "1fr";
    controls.forEach((control) => {
      if (!GRIP_STATE[control.side]) {
        GRIP_STATE[control.side] = gripperStateFromValue(
          control,
          control.initial_value,
        ) || "close";
      }
      const cap = document.createElement("div");
      cap.className = "grip-cap";
      const lbl = document.createElement("div");
      lbl.className = "grip-cap-lbl";
      lbl.textContent = controls.length > 1 ? control.label : "GRIPPER";
      cap.appendChild(lbl);

      const sw = document.createElement("div");
      sw.className = "grip-sw";
      sw.dataset.grip = control.side;
      setCommandMetadata(sw, "web:gripper:{side}:{state}:{lock}", true);
      const isOpen = GRIP_STATE[control.side] === "open";
      sw.classList.toggle("on", isOpen);
      sw.innerHTML = `<span class="grip-knob">${isOpen ? "open" : "close"}</span>`;
      sw.onclick = () => {
        const state = GRIP_STATE[control.side] === "open" ? "close" : "open";
        GRIP_STATE[control.side] = state;
        apiPost("/api/gripper", { side: control.side, state, lock: GRIP_FORCE });
        syncGripperCaps();
      };
      cap.appendChild(sw);
      caps.appendChild(cap);
    });
    host.appendChild(caps);

    const force = document.createElement("label");
    force.className = "grip-force";
    const txt = document.createElement("span");
    txt.className = "grip-force-txt";
    const title = document.createElement("span");
    title.className = "grip-force-title";
    title.textContent = t("debug.forceLock");
    force.title = t("debug.overridePolicy");
    txt.appendChild(title);
    const fsw = document.createElement("span");
    fsw.className = "ios-sw" + (GRIP_FORCE ? " on" : "");
    force.setAttribute("role", "switch");
    force.setAttribute("aria-checked", String(GRIP_FORCE));
    force.tabIndex = 0;
    force.appendChild(txt);
    force.appendChild(fsw);
    force.onclick = () => {
      GRIP_FORCE = !GRIP_FORCE;
      document.querySelectorAll(".grip-force").forEach((control) => {
        control.setAttribute("aria-checked", String(GRIP_FORCE));
        control.querySelector(".ios-sw")?.classList.toggle("on", GRIP_FORCE);
      });
      if (!GRIP_FORCE) apiPost("/api/gripper_unlock", {});
    };
    force.onkeydown = (event) => {
      if (event.key === " " || event.key === "Enter") { event.preventDefault(); force.onclick(); }
    };
    host.appendChild(force);
  }

function syncGripperCaps() {
    document.querySelectorAll(".grip-sw").forEach((sw) => {
      const isOpen = GRIP_STATE[sw.dataset.grip] === "open";
      sw.classList.toggle("on", isOpen);
      const knob = sw.querySelector(".grip-knob");
      if (knob) knob.textContent = isOpen ? "open" : "close";
    });
  }

function renderGripperButtons() {
    buildGripperCaps($("gripper-buttons"));
  }

function renderRlGripper(enabled) {
    const host = $("rl-gripper-buttons");
    const state = $("rl-gripper-state");
    if (!host || !state) return;
    if (!enabled) {
      host.innerHTML = "";
      host.dataset.ready = "";
      state.style.display = "";
      return;
    }
    if (host.dataset.ready !== "1") {
      buildGripperCaps(host);
      host.dataset.ready = "1";
    }
    state.style.display = "none";
  }

function renderConfig() {
    $("t-robot").textContent = S.CFG.robot_type || "—";
    renderGripperButtons();
    $("prompt-title").textContent = "TASK";
    $("prompt-n").textContent = S.CFG.tasks.length;
    renderPromptButtons("prompt-list");
    renderDebugModels();
    initLocalHistory();
    if ($("debug-new-run")) {
      $("debug-new-run").onclick = newDebugRun;
      setCommandMetadata($("debug-new-run"), "web:new_debug_run");
    }
    const approvalStop = $("debug-approval-stop");
    if (approvalStop) approvalStop.onclick = () => { cancelDebugIntent(); return dispatchDebugAction("stop"); };
    const promptForm = $("debug-prompt-form");
    const promptInput = $("debug-prompt-input");
    if (promptForm && promptInput) {
      promptInput.oninput = () => { promptInput.dataset.dirty = "1"; };
      promptInput.onkeydown = (event) => {
        if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
          event.preventDefault();
          promptForm.requestSubmit();
        }
      };
      promptForm.onsubmit = submitDebugPrompt;
      document.querySelectorAll(".debug-composer details").forEach((menu) => {
        menu.ontoggle = () => {
          if (!menu.open) return;
          document.querySelectorAll(".debug-composer details").forEach((other) => {
            if (other !== menu) other.open = false;
          });
        };
      });
    }
    renderCollectTaskButtons();
    renderModeButtons("mode-list");
    renderModeButtons("replay-mode-list");
    // Pick the default run mode on the backend if nothing is chosen yet. Under eval the
    // mode is dictated by the config's cli_mode (e.g. REAL for table_tennis): push that so
    // a directly-entered eval runs on the real arm, instead of the SIM fallback below
    // which (when STATUS is still empty at boot) would silently run trials in SIM — no
    // real-arm motion, instant reset — until a model A->B switch re-selected REAL.
    if (S.ACTIVE_TAB === "debug" && !evalEnabled()) {
      syncDebugDefaultMode(S.STATUS);
    } else if (evalEnabled()) {
      const wantMode = evalCfg().cli_mode || "real";
      if ((!S.STATUS || !S.STATUS.cli_mode || S.STATUS.cli_mode === "select") && S.CFG.modes.includes(wantMode)) {
        if (S.STATUS) S.STATUS.cli_mode = wantMode;
        apiPost("/api/select_mode", { mode: wantMode });
      }
    } else if (S.ACTIVE_TAB !== "rl" && (!S.STATUS || !S.STATUS.cli_mode || S.STATUS.cli_mode === "select") && S.CFG.modes.includes("sim")) {
      // SIM is the default run mode for the plain console tabs.
      if (S.STATUS) S.STATUS.cli_mode = "sim";
      apiPost("/api/select_mode", { mode: "sim" });
    }

    $("strategy-h").style.display = "block";
    $("strategy-list").style.display = "block";
    const sl = $("strategy-list"); sl.innerHTML = "";
    setCommandMetadata(sl, "web:select_strategy:{strategy}", true);
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.disabled = true;
    placeholder.textContent = "SELECT STRATEGY";
    sl.appendChild(placeholder);
    S.CFG.strategies.forEach((s, i) => {
      const opt = document.createElement("option");
      opt.value = s.key;
      opt.dataset.label = `${s.key} · ${s.type}`;
      opt.textContent = `${String(i + 1).padStart(2, "0")} ${s.key} · ${s.type}`;
      sl.appendChild(opt);
    });
    sl.onchange = () => {
      const key = sl.value;
      if (!key) return;
      mark("strategy-list", "strategy", key);
      cancelDebugIntent();
      S.STATUS.selected_strategy = key;
      apiPost("/api/select_strategy", { strategy: key });
      renderTune(key);
      updateGuide();
    };
    mark("strategy-list", "strategy", S.STATUS && S.STATUS.selected_strategy);
    $("panel-gripper").style.display = "block";
    $("panel-tune").style.display = "block";
    renderReplayConfig();
    renderTune(S.STATUS && S.STATUS.selected_strategy);
    renderManualTune();
    // MANUAL tab is always reachable now; its CONNECT button arms the live feed.
    // manual_capable just tells the operator whether the launch transport is a real
    // arm (zmq/ros) before they try to connect.
    renderManualConn();
    updateGuide();
  }

function renderReplayConfig() {
    const n = S.STATUS.replay_n_episodes || S.CFG.n_episodes || 0;
    $("replay-episode-n").textContent = n;
    $("replay-qc-box").style.display = S.qcMode ? "flex" : "none";
    const input = $("replay-episode-input");
    if (n > 0) input.max = String(Math.max(0, n - 1));
    const datasetInput = $("replay-dataset-input");
    if (document.activeElement !== datasetInput && !datasetInput.value && S.STATUS.replay_dataset_dir) {
      datasetInput.value = S.STATUS.replay_dataset_dir;
    }

    const inferReplayVideoKeys = (candidates, selected) => {
      const keys = {};
      const cams = S.CFG.camera_keys || [];
      cams.forEach((cam) => {
        const match = (candidates || []).find((c) => c === `observation.images.${cam}` || c.endsWith(`.${cam}`));
        if (match) keys[cam] = match;
      });
      if (!Object.keys(keys).length && selected) {
        keys[cams[0] || "cam_high"] = selected;
      }
      return keys;
    };

    const replayActionKeyForMode = (mode) => {
      if (mode === "eef") {
        const match = replayActionCandidates.find((key) => {
          const normalized = key.toLowerCase().replace(/[./]/g, "_");
          return normalized === "action_eef" || normalized === "actions_eef" ||
            (normalized.startsWith("action") && normalized.includes("eef"));
        });
        if (match) return match;
      }
      return replayDefaultKeys.action || "action";
    };

    const inspectDataset = async (dir) => {
      $("replay-episode-task").textContent = `inspecting ${dir}…`;
      const r = await apiPost(
        "/api/inspect_dataset",
        { dataset_dir: dir },
        { timeoutMs: 0 },
      );
      if (!r.ok) {
        if (S.pendingQcLoad && S.pendingQcLoad.dir === dir) S.pendingQcLoad = null;
        $("replay-episode-task").textContent = `✗ ${r.error || "cannot read dataset"}`;
        return false;
      }
      replayActionCandidates = r.keys.action.candidates || [];
      replayDefaultKeys = {
        action: r.keys.action.default || "action",
        state: r.keys.state.default || "observation.state",
      };
      S.replayVideoKeys = inferReplayVideoKeys(r.keys.image.candidates, r.keys.image.default);
      replayInspectedDir = dir;
      S.STATUS.replay_n_episodes = r.n_episodes;
      $("replay-episode-n").textContent = r.n_episodes;
      return true;
    };

    const confirm = async () => {
      const id = parseInt(input.value, 10);
      if (Number.isNaN(id) || id < 0) {
        $("replay-episode-task").textContent = "✗ invalid episode id";
        return;
      }
      S._setupFired = false;
      S._setupPaused = false;
      const dir = (datasetInput.value || "").trim();
      if (!dir && S.CFG.is_replay) {
        if (n > 0 && id >= n) { $("replay-episode-task").textContent = `✗ episode id must be in 0..${n - 1}`; return; }
        $("replay-episode-task").textContent = `episode ${id} · loading…`;
        apiPost("/api/select_episode", { episode: id });
        updateGuide();
        return;
      }
      if (!dir) { $("replay-episode-task").textContent = "✗ fill the dataset dir first"; return; }
      const hasInspectedDir = replayInspectedDir === dir;
      const total = hasInspectedDir ? (S.STATUS.replay_n_episodes || 0) : 0;
      if (total > 0 && id >= total) {
        $("replay-episode-task").textContent = `✗ episode id must be in 0..${total - 1}`;
        return;
      }
      $("replay-episode-task").textContent = `loading ${dir} · episode ${id}…`;
      S.qcEpisode = id;
      $("replay-qc-note").value = "";
      $("replay-qc-status").textContent = `QC episode ${id}: mark pass / fail`;
      if (S.qcMode) loadAnnotation(dir, id);
      const actionMode = $("replay-key-action-mode").value || "joint";
      const loadKeys = hasInspectedDir
        ? { ...replayDefaultKeys, action: replayActionKeyForMode(actionMode) }
        : {};
      const loadVideoKeys = hasInspectedDir ? S.replayVideoKeys : {};
      S.replaySeriesKey = null;
      S.replayLoadPending = true;
      replayStop();
      try {
        const load = await apiPost("/api/load_replay_dataset",
          {
            dataset_dir: dir,
            episode: id,
            keys: loadKeys,
            video_keys: loadVideoKeys,
            action_mode: actionMode,
          },
          { timeoutMs: 0 },
        );
        if (!load.ok) {
          $("replay-episode-task").textContent = `✗ ${load.error || "cannot load episode"}`;
          return;
        }
        if (load.n_episodes != null) {
          S.STATUS.replay_n_episodes = load.n_episodes;
          $("replay-episode-n").textContent = load.n_episodes;
        }
        await loadMountedReplaySeries(load);
      } finally {
        S.replayLoadPending = false;
      }
      updateGuide();
    };

    // QC deep-link: inspect then auto-load the requested episode in one go.
    if (S.pendingQcLoad && S.pendingQcLoad.dir) {
      const ql = S.pendingQcLoad;
      S.pendingQcLoad = null;
      (async () => {
        datasetInput.value = ql.dir;
        if (!(await inspectDataset(ql.dir))) return;
        const total = S.STATUS.replay_n_episodes || 0;
        input.value = String(Math.min(ql.episode, Math.max(0, total - 1)));
        if (total > 0) confirm();
      })();
    }

    $("replay-b-episode-confirm").onclick = confirm;
    input.onkeydown = (e) => { if (e.key === "Enter") confirm(); };

    // Load the next episode in the dataset; reuses confirm()'s inspect+load path.
    $("replay-b-episode-next").onclick = () => {
      const cur = S.STATUS && typeof S.STATUS.replay_episode_id === "number" ? S.STATUS.replay_episode_id : -1;
      const total = (S.STATUS && S.STATUS.replay_n_episodes) || 0;
      const next = cur + 1;
      if (cur < 0 || (total > 0 && next >= total)) return;
      input.value = String(next);
      confirm();
    };

    const applyReplayTune = async () => {
      const fps = parseInt($("replay-tune-fps").value, 10);
      if (Number.isNaN(fps) || fps < 1) return;
      $("replay-tune-status").textContent = "applying…";
      const r = await apiPost("/api/update_infer_params", {
        replay_fps: fps,
      });
      $("replay-tune-status").textContent = r.ok ? "applied" : "failed: " + (r.error || "unknown");
    };
    $("b-replay-tune-apply").onclick = applyReplayTune;
    $("replay-tune-fps").onkeydown = (e) => { if (e.key === "Enter") applyReplayTune(); };
  }

function renderTune(strategyKey) {
    if (!S.CFG) return;
    $("tune-inference-rate").value = S.CFG.inference_rate != null ? S.CFG.inference_rate : "";
    $("tune-publish-rate").value = S.CFG.publish_rate != null ? S.CFG.publish_rate : "";
    const strat = (S.CFG.strategies || []).find((s) => s.key === strategyKey);
    const box = $("tune-strategy-args"); box.innerHTML = "";
    if (!strat) return;
    const fields = strat.fields || [];
    const args = strat.args || {};
    fields.forEach(({ key, label, min, step }) => {
      const row = document.createElement("div"); row.className = "tune-row";
      const span = document.createElement("span"); span.textContent = label;
      const inp = document.createElement("input");
      inp.dataset.arg = key;
      if (step === null) { inp.type = "text"; } else { inp.type = "number"; inp.min = min; inp.step = step; }
      inp.value = args[key] != null ? args[key] : "";
      row.appendChild(span); row.appendChild(inp); box.appendChild(row);
    });
  }

function renderManualTune() {
    if (!S.CFG) return;
    const input = $("manual-tune-publish-rate");
    if (input && document.activeElement !== input) {
      input.value = S.CFG.publish_rate != null ? S.CFG.publish_rate : "";
    }
  }

async function applyTune() {
    const key = S.STATUS && S.STATUS.selected_strategy;
    const body = {
      inference_rate: parseFloat($("tune-inference-rate").value),
      publish_rate: parseInt($("tune-publish-rate").value, 10),
    };
    if (key) {
      const args = {};
      $("tune-strategy-args").querySelectorAll("input").forEach((inp) => {
        const v = inp.value.trim();
        if (v === "") return;
        args[inp.dataset.arg] = inp.type === "number" ? Number(v) : v;
      });
      body.strategies = { [key]: args };
    }
    $("tune-status").textContent = "applying…";
    try {
      const r = await apiPost("/api/update_infer_params", body);
      if (r.ok) {
        S.CFG.inference_rate = body.inference_rate;
        S.CFG.publish_rate = body.publish_rate;
      }
      $("tune-status").textContent = r.ok ? "applied" : "failed: " + (r.error || "unknown");
    } catch (e) {
      $("tune-status").textContent = "failed: " + e;
    }
  }

async function applyManualTune() {
    const publishRate = parseInt($("manual-tune-publish-rate").value, 10);
    if (Number.isNaN(publishRate) || publishRate < 1) return;
    $("manual-tune-status").textContent = "applying…";
    try {
      const r = await apiPost("/api/update_infer_params", { publish_rate: publishRate });
      if (r.ok) {
        S.CFG.publish_rate = publishRate;
        const debugInput = $("tune-publish-rate");
        if (debugInput && document.activeElement !== debugInput) debugInput.value = String(publishRate);
      }
      $("manual-tune-status").textContent = r.ok ? "applied" : "failed: " + (r.error || "unknown");
    } catch (e) {
      $("manual-tune-status").textContent = "failed: " + e;
    }
  }

// ===== manual =====

function enterManualSim() {
    S.manualActive = !S.STATUS.collection_teleop_armed;
    if (S.manualActive) {
      // MANUAL is the real-device control surface; selecting it requests the
      // transport immediately so START never depends on a separate connect click.
      S.realRequested = true;
      apiPost("/api/select_mode", { mode: "manual" });
    }
    renderManualConn();
    renderControl();
  }

function renderControl() {
    const config = S.CFG;
    if (!config) return false;
    renderDeviceSettings();
    const source = config.collection.teleop;
    const teleop = config.device_selection.teleop !== "joint";
    const name = source.client_type === "vr_webxr" ? "VR" : source.client_type || "LEADER";
    document.querySelectorAll(".control-joints").forEach(panel => { panel.hidden = false; });
    const motionOwnedByTeleop = !!S.STATUS.collection_teleop_armed;
    S.manualActive = !motionOwnedByTeleop;
    renderManualConn();
    if (motionOwnedByTeleop) {
      $("bm-connect").disabled = true;
      $("bm-send").disabled = true;
      $("bm-home").disabled = true;
    }
    buildManualSliders(S.STATUS.manual_qpos);
    const manual = S.STATUS.cli_mode === "manual";
    const saved = S.STATUS.manual_home_save;
    if (pendingHomeRevision !== (saved?.revision || 0)) pendingHomeRevision = null;
    const saving = pendingHomeRevision !== null;
    $("bm-save-target").disabled = saving || !manual || !S.manualActive || !S._manualSlidersBuilt;
    $("bm-save-measured").disabled = saving || !manual || !S.CFG.manual_capable || !S.STATUS.transport_connected;
    $("manual-home-status").textContent = saving ? t("manual.savingHome")
      : saved?.ok ? t("manual.homeSaved") : (saved?.error || "");
    document.querySelectorAll("#manual-sliders-m input").forEach(input => {
      input.disabled = motionOwnedByTeleop;
    });
    if (!teleop) return false;
    const status = S.STATUS;
    const armed = !!status.collection_teleop_armed;
    $("control-arm-enable").checked = armed;
    $("control-arm-enable").disabled = !armed && !status.transport_connected;
    $("manual-conn").textContent = `${name} · ${armed ? t("state.enabled") : t("state.locked")}`;
    return true;
  }

function renderManualConn() {
    const btn = $("bm-connect");
    const conn = $("manual-conn");
    const send = $("bm-send");
    btn.hidden = true;
    setCommandMetadata(btn, S.realRequested ? "web:disconnect" : "web:connect");
    setCommandMetadata(send, S.manualDispatching ? "web:halt" : "web:manual_send");
    const capable = !!(S.CFG && S.CFG.manual_capable);
    conn.style.display = "";
    conn.classList.remove("ok", "armed", "err");
    if (!capable) {
      S.manualDispatching = false;
      // No real-robot transport at all: SIM debug still works, REAL is unavailable.
      conn.textContent = t("manual.simNoRobot");
      btn.textContent = t("manual.connectReal");
      btn.disabled = true;
      btn.classList.add("primary");
    } else if (S.realRequested && S.realConnected) {
      conn.textContent = t("manual.realLive");
      conn.classList.add("ok");
      btn.textContent = t("manual.disconnect");
      btn.disabled = false;
      btn.classList.remove("primary");
    } else if (S.realRequested && !S.realConnected) {
      conn.textContent = t("manual.waitingRobot");
      conn.classList.add("armed");
      btn.textContent = t("manual.cancel");
      btn.disabled = false;
      btn.classList.remove("primary");
    } else {
      S.manualDispatching = false;
      conn.textContent = t("manual.simConnectHint");
      btn.textContent = t("manual.connectReal");
      btn.disabled = false;
      btn.classList.add("primary");
    }
    // HOME drives the sim preview — available in SIM debug. SEND TO REAL
    // needs a live hardware link.
    $("bm-home").disabled = !S.manualActive;
    send.textContent = S.manualDispatching ? t("manual.stop") : t("manual.sendReal");
    send.classList.toggle("primary", !S.manualDispatching);
    send.classList.toggle("danger", S.manualDispatching);
    send.disabled = S.manualDispatching ? !S.realRequested : !(S.realRequested && S.realConnected);
  }

function syncManualDispatchState(status) {
    const active = !!status.manual_publish_active;
    if (!active) S.manualDispatchStopPending = false;
    if (S.manualDispatchStopPending && active) return;
    if (S.manualDispatching !== active) {
      S.manualDispatching = active;
      renderManualConn();
    }
  }

function manualConnect() {
    S.realRequested = true;
    renderManualConn();
  }

function manualDisconnect() {
    S.realRequested = false;
    S.realConnected = false;
    S.manualDispatching = false;
    S.manualDispatchStopPending = false;
    renderManualConn();
  }

async function manualDispatchToggle() {
    if (S.manualDispatching) {
      S.manualDispatching = false;
      S.manualDispatchStopPending = true;
      renderManualConn();
      return apiPost("/api/halt");
    }
    S.manualDispatching = true;
    S.manualDispatchStopPending = false;
    renderManualConn();
    await flushManualQpos();
    return apiPost("/api/manual_send");
  }

let _manualQpos = [];
let _manualCurrentQpos = [];

let _manualSendTimer = null;

// Sliders are a command input the server echoes back one round-trip late. Suppress
// echo writes for a short window after the operator last touched a slider, so a stale
// (or lagging real-robot) value can't fight the drag — activeElement alone misses
// touch/trackpad drags that never focus the input, and the instant after mouseup.
let _manualEditTs = 0;
const MANUAL_ECHO_SUPPRESS_MS = 400;

let pendingHomeRevision = null;

async function saveManualHome(source) {
    pendingHomeRevision = S.STATUS.manual_home_save?.revision || 0;
    renderControl();
    const body = { robot: S.CFG.robot_type, source };
    if (source === "target") body.qpos = _manualQpos.slice();
    try {
      const result = await apiPost("/api/manual_save_home", body);
      if (result.ok === false) throw new Error(result.error);
    } catch (error) {
      pendingHomeRevision = null;
      renderControl();
      window.alert(error.message);
    }
  }

async function flushManualQpos() {
    if (_manualSendTimer) {
      clearTimeout(_manualSendTimer);
      _manualSendTimer = null;
    }
    if (!_manualQpos.length) return;
    await apiPost("/api/manual_qpos", { qpos: _manualQpos.slice() });
  }

function sendManualQpos() {
    if (_manualSendTimer) return;
    _manualSendTimer = setTimeout(() => {
      _manualSendTimer = null;
      flushManualQpos();
    }, 50);  // debounce slider drags
  }

function buildManualSliders(qpos) {
    if (S._manualSlidersBuilt || !qpos || !qpos.length) return;
    _manualQpos = qpos.slice();
    const limits = S.CFG.manual_qpos_limits;
    if (!limits || limits.length !== qpos.length) {
      const nLimits = limits ? limits.length : 0;
      throw new Error(`manual_qpos_limits length mismatch: got ${nLimits}, qpos ${qpos.length}`);
    }
    const host = $("manual-sliders-m");
    host.innerHTML = "";
    const joints = S.CFG.manual_joint_groups.flatMap(group =>
      group.joints.map((name, index) => ({name, group: group.name, first: index === 0})));
    qpos.forEach((v, i) => {
      const limit = limits[i];
      const joint = joints[i];
      if (joint.first) {
        const heading = document.createElement("div");
        heading.className = "ms-group";
        heading.textContent = joint.group;
        host.appendChild(heading);
      }
      const row = document.createElement("div"); row.className = "ms-row";
      row.innerHTML =
        `<label class="ms-j" for="ms-joint-${i}"></label>` +
        `<input id="ms-joint-${i}" type="range" min="${limit.min}" max="${limit.max}" step="${limit.step}" value="${v}" data-j="${i}">` +
        `<span class="ms-x"><span id="ms-target-${i}">${v.toFixed(3)}</span>` +
        `<span class="ms-sep">/</span><span class="ms-current" id="ms-current-${i}">—</span></span>`;
      const range = row.querySelector("input");
      row.querySelector("label").textContent = joint.name;
      range.setAttribute("aria-label", `${joint.group}: ${joint.name}`);
      range.oninput = (e) => {
        const idx = i, val = parseFloat(e.target.value);
        _manualQpos[idx] = val;
        _manualEditTs = Date.now();
        $(`ms-target-${idx}`).textContent = val.toFixed(3);
        sendManualQpos();
      };
      host.appendChild(row);
    });
    S._manualSlidersBuilt = true;
  }

function syncManualSliders(qpos) {
    if (!S._manualSlidersBuilt || !qpos) return;
    if (Date.now() - _manualEditTs < MANUAL_ECHO_SUPPRESS_MS) return;
    qpos.forEach((v, i) => {
      const range = document.querySelector(`#manual-sliders-m input[data-j="${i}"]`);
      if (!range || document.activeElement === range) return;
      if (Math.abs(parseFloat(range.value) - v) > 1e-4) {
        range.value = v;
        _manualQpos[i] = v;
        const x = $(`ms-target-${i}`); if (x) x.textContent = v.toFixed(3);
      }
    });
  }

function renderManualCurrent(qpos) {
    if (!S.manualActive || S.ACTIVE_TAB !== "manual" || !qpos) return;
    _manualCurrentQpos = qpos.slice();
    _manualCurrentQpos.forEach((v, i) => {
      const current = $(`ms-current-${i}`);
      if (current) current.textContent = Number(v).toFixed(3);
    });
  }

function renderManualTarget(qpos) {
    if (!S.manualActive || S.ACTIVE_TAB !== "manual") return;
    buildManualSliders(qpos);
    syncManualSliders(qpos);
  }

export {
  cancelDebugIntent, applyRunControlStatus, applyStatus, mark, pauseSetup, replayIsLocalMode, resumeSetup,
  retrySetup, setPanel, startRunFromDebug, syncChip, uiMode, updateGuide,
  applyTune, applyManualTune, collectSetValue, selectCollectSet, collectTaskIndexValue,
  collectTaskValue, renderConfig, applyCollectTaskSelection, syncCollectTaskNavigation,
  renderRlGripper,
  enterManualSim, manualConnect, manualDisconnect, manualDispatchToggle,
  renderManualConn, renderManualCurrent, renderManualTarget, saveManualHome,
  syncGripperState,
};
