(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const ui = {
    status: $("status"), statusText: $("statusText"), sessionLabel: $("sessionLabel"),
    streamState: $("streamState"), micButton: $("micButton"), stopButton: $("stopButton"),
    configSelect: $("configSelect"),
    fileInput: $("fileInput"), fileButton: $("fileButton"), muteFile: $("muteFile"),
    demoButton: $("demoButton"), demoNotice: $("demoNotice"),
    committedText: $("committedText"), previewText: $("previewText"), finalText: $("finalText"),
    finalBadge: $("finalBadge"), transcriptText: $("transcriptText"), emptyState: $("emptyState"),
    transcriptDisplay: $("transcriptDisplay"), audioTime: $("audioTime"), eventCount: $("eventCount"),
    tokenCount: $("tokenCount"), eventLog: $("eventLog"), clearLogButton: $("clearLogButton"),
    levelFill: $("levelFill"), audioLevel: $("audioLevel")
  };

  let mode = "idle";
  let sid = null;
  let eventSource = null;
  let audioContext = null;
  let microphone = null;
  let captureSource = null;
  let workletNode = null;
  let workletSink = null;
  let workletLoaded = false;
  let workletFlushResolve = null;
  let processorNode = null;
  let carry = [];
  let carryPeak = 0;
  let dspMode = "idle";
  let dspFallbackReason = null;
  let channelWarning = null;
  let fileSource = null;
  let fileTimer = null;
  let sendChain = Promise.resolve();
  let sentAudioSeconds = 0;
  let totalEvents = 0;
  let demoActive = false;
  let demoTimers = [];

  function errorMessage(error) {
    return error && error.message ? error.message : String(error);
  }

  function updateControls() {
    const busy = Boolean(sid) || ["starting", "live", "stopping", "demo"].includes(mode);
    ui.micButton.disabled = busy;
    ui.configSelect.disabled = busy;
    ui.fileInput.disabled = busy;
    ui.fileButton.disabled = busy || !(ui.fileInput.files && ui.fileInput.files.length);
    ui.stopButton.disabled = mode !== "live";
    ui.demoButton.disabled = busy;
    const labels = {idle: "Idle", starting: "Starting", live: "Live", stopping: "Finalizing",
      done: "Ready", error: "Error", demo: "UI demo"};
    ui.streamState.textContent = labels[mode] || mode;
    ui.streamState.dataset.state = mode === "live" ? "live" : (mode === "error" ? "error" : "idle");
    ui.sessionLabel.textContent = sid ? `Session ${sid}` : (demoActive ? "Synthetic UI demo" : "No active session");
  }

  function setStatus(message, nextMode) {
    if (nextMode) mode = nextMode;
    ui.statusText.textContent = message;
    ui.status.dataset.state = mode === "error" ? "error" : (mode === "demo" ? "demo" :
      (["starting", "live", "stopping"].includes(mode) ? "live" : "idle"));
    updateControls();
  }

  function setTranscript(committed, preview) {
    ui.committedText.textContent = committed || "";
    ui.previewText.textContent = preview || "";
    const hasText = Boolean(committed || preview);
    ui.transcriptText.hidden = !hasText;
    ui.emptyState.hidden = hasText;
    ui.transcriptDisplay.scrollTop = ui.transcriptDisplay.scrollHeight;
  }

  function setLevel(peak) {
    const value = Math.max(0, Math.min(100, Math.round((Number(peak) || 0) * 100)));
    ui.levelFill.style.width = `${value}%`;
    ui.audioLevel.setAttribute("aria-valuenow", String(value));
  }

  function clearEventLog() {
    ui.eventLog.replaceChildren();
    const empty = document.createElement("li");
    empty.id = "eventEmpty";
    empty.className = "event-empty";
    empty.textContent = "Session events will appear here.";
    ui.eventLog.appendChild(empty);
    totalEvents = 0;
    ui.eventCount.textContent = "0";
  }

  function resetTranscript() {
    setTranscript("", "");
    ui.finalText.textContent = "The finalized transcript will be preserved here when you stop.";
    ui.finalText.dataset.final = "false";
    ui.finalBadge.textContent = "Waiting";
    ui.finalBadge.dataset.final = "false";
    ui.audioTime.textContent = "0.0 s";
    ui.tokenCount.textContent = "—";
    sentAudioSeconds = 0;
    setLevel(0);
    clearEventLog();
  }

  function logEvent(event) {
    const placeholder = $("eventEmpty");
    if (placeholder) placeholder.remove();
    totalEvents += 1;
    ui.eventCount.textContent = String(totalEvents);
    const item = document.createElement("li");
    const kind = String(event.event_type || "unknown");
    item.className = "event-item";
    item.dataset.kind = kind;
    const dot = document.createElement("span");
    dot.className = "event-dot";
    dot.setAttribute("aria-hidden", "true");
    const body = document.createElement("div");
    const name = document.createElement("span");
    name.className = "event-name";
    name.textContent = kind;
    const detail = document.createElement("span");
    detail.className = "event-detail";
    const details = [];
    if (event.synthetic) details.push("synthetic · no ASR");
    if (event.alignment_clock) details.push(event.alignment_clock);
    if (event.revision !== undefined) details.push(`revision ${event.revision}`);
    if (event.error) details.push(String(event.error));
    detail.textContent = details.join(" · ");
    body.append(name, detail);
    const time = document.createElement("span");
    time.className = "event-time";
    time.textContent = Number.isFinite(Number(event.event_wall_s)) ? `+${Number(event.event_wall_s).toFixed(2)}s` : "wall";
    item.append(dot, body, time);
    ui.eventLog.appendChild(item);
    while (ui.eventLog.children.length > 120) ui.eventLog.firstElementChild.remove();
    ui.eventLog.scrollTop = ui.eventLog.scrollHeight;
  }

  function finishDone() {
    const hadError = mode === "error";
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    stopFilePlayback(true);
    sid = null;
    cleanupCapture();
    mode = hadError ? "error" : (demoActive ? "done" : "done");
    if (!hadError) {
      setStatus(demoActive ? "Interface demo complete · no ASR was run." : "Session closed. Start another when ready.", "done");
    } else {
      updateControls();
    }
  }

  function handleEvent(event) {
    if (!event || typeof event !== "object") return;
    logEvent(event);
    const synthetic = Boolean(event.synthetic);
    switch (event.event_type) {
      case "started":
        if (synthetic) setStatus("UI demo · synthetic events only · no ASR.", "demo");
        else setStatus("Engine ready. Waiting for audio…");
        break;
      case "words_committed":
        setTranscript(String(event.text || ""), "");
        if (synthetic) setStatus("UI demo · committed event rendered · no ASR.", "demo");
        else setStatus(`Streaming · committed revision ${event.revision ?? "—"}`);
        break;
      case "preview_updated": {
        const committed = String(event.committed_text || "");
        const preview = String(event.preview_text ?? event.text ?? "");
        setTranscript(committed, preview);
        if (synthetic) setStatus("UI demo · revisable preview rendered · no ASR.", "demo");
        else setStatus(`Streaming · preview revision ${event.revision ?? "—"}`);
        break;
      }
      case "segment_finalized": {
        const final = String(event.text || "");
        setTranscript(final, "");
        ui.finalText.textContent = final || "No recognized speech.";
        ui.finalText.dataset.final = "true";
        ui.finalBadge.textContent = "Final";
        ui.finalBadge.dataset.final = "true";
        ui.tokenCount.textContent = String(event.final_token_count ?? 0);
        if (event.stats && Number.isFinite(Number(event.stats.audio_s))) {
          ui.audioTime.textContent = `${Number(event.stats.audio_s).toFixed(1)} s`;
        }
        if (synthetic) setStatus("UI demo · final event rendered · no ASR.", "demo");
        else setStatus("Final transcript ready. Closing the session…");
        break;
      }
      case "error":
        setTranscript(ui.committedText.textContent, "");
        setStatus(`Engine error: ${event.error || "unknown error"}`, "error");
        break;
      case "done":
        finishDone();
        break;
      default:
        break;
    }
  }

  function ensureAudioContext() {
    if (audioContext && audioContext.state !== "closed") return audioContext;
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error("Web Audio is not supported by this browser");
    try {
      audioContext = new AudioContextClass({sampleRate: 16000});
    } catch (_) {
      audioContext = new AudioContextClass();
    }
    workletLoaded = false;
    return audioContext;
  }

  function floatToInt16(samples) {
    const output = new Int16Array(samples.length);
    for (let i = 0; i < samples.length; i += 1) {
      const value = Math.max(-1, Math.min(1, samples[i]));
      output[i] = Math.round(value * 32767);
    }
    return output;
  }

  function postAudio(samples, sampleRate) {
    if (!sid || !samples.length) return;
    const targetSid = sid;
    sentAudioSeconds += samples.length / sampleRate;
    ui.audioTime.textContent = `${sentAudioSeconds.toFixed(1)} s`;
    const body = floatToInt16(samples).buffer;
    sendChain = sendChain.catch(() => {}).then(async () => {
      const response = await fetch(`/api/audio?sid=${encodeURIComponent(targetSid)}&sr=${sampleRate}`, {
        method: "POST", body
      });
      if (!response.ok) throw new Error(`audio upload failed (${response.status})`);
    }).catch(error => {
      if (sid === targetSid) void unwindSession(`Audio upload error: ${errorMessage(error)}`);
    });
  }

  function onBatch(samples, peak, sampleRate) {
    if (!sid) return;
    setLevel(peak);
    postAudio(samples, sampleRate || (audioContext ? audioContext.sampleRate : 16000));
  }

  function cleanupCapture() {
    if (captureSource) {
      try { captureSource.disconnect(); } catch (_) {}
      captureSource = null;
    }
    if (workletNode) {
      try { workletNode.port.onmessage = null; workletNode.disconnect(); } catch (_) {}
      workletNode = null;
    }
    if (workletSink) {
      try { workletSink.disconnect(); } catch (_) {}
      workletSink = null;
    }
    if (processorNode) {
      try { processorNode.onaudioprocess = null; processorNode.disconnect(); } catch (_) {}
      processorNode = null;
    }
    if (microphone) {
      microphone.getTracks().forEach(track => track.stop());
      microphone = null;
    }
    carry = [];
    carryPeak = 0;
    setLevel(0);
  }

  function stopFilePlayback(manual) {
    if (fileTimer) {
      clearInterval(fileTimer);
      fileTimer = null;
    }
    if (!fileSource) return;
    fileSource.onended = null;
    if (manual) { try { fileSource.stop(); } catch (_) {} }
    try { fileSource.disconnect(); } catch (_) {}
    fileSource = null;
  }

  async function unwindSession(message) {
    const targetSid = sid;
    sid = null;
    stopFilePlayback(true);
    if (eventSource) {
      const source = eventSource;
      eventSource = null;
      source.close();
    }
    cleanupCapture();
    setStatus(message, "error");
    if (targetSid) {
      try { await fetch(`/api/stop?sid=${encodeURIComponent(targetSid)}`, {method: "POST"}); } catch (_) {}
    }
  }

  function downmixBufferToMono(audioBuffer) {
    const nCh = Math.max(0, Number(audioBuffer && audioBuffer.numberOfChannels) || 1);
    const ch0 = audioBuffer.getChannelData(0);
    if (nCh <= 1) return {samples: ch0, mode: "mono_passthrough", warning: null};
    const channels = [];
    const rms = [];
    let maxRms = 0;
    let bestCh = 0;
    for (let c = 0; c < nCh; c += 1) {
      const data = audioBuffer.getChannelData(c);
      channels.push(data);
      let sumSq = 0;
      for (let i = 0; i < data.length; i += 1) sumSq += data[i] * data[i];
      const r = data.length ? Math.sqrt(sumSq / data.length) : 0;
      rms.push(r);
      if (r > maxRms) { maxRms = r; bestCh = c; }
    }
    if (maxRms === 0) return {samples: ch0, mode: "silence", warning: null};
    if (nCh === 2) {
      const minRms = Math.min(rms[0], rms[1]);
      if (minRms < 1e-3 * maxRms) {
        return {
          samples: channels[bestCh],
          mode: `active_channel_${bestCh}`,
          warning: `stereo channel ${1 - bestCh} near-silent; kept channel ${bestCh}`
        };
      }
      let dot = 0;
      for (let i = 0; i < ch0.length; i += 1) dot += channels[0][i] * channels[1][i];
      const corr = dot / (rms[0] * rms[1] * ch0.length);
      if (corr <= -0.2) {
        return {
          samples: channels[bestCh],
          mode: `anti_phase_channel_${bestCh}`,
          warning: `stereo anti-phase detected (corr=${corr.toFixed(3)}); kept channel ${bestCh}`
        };
      }
      const mixed = new Float32Array(ch0.length);
      for (let i = 0; i < ch0.length; i += 1) mixed[i] = 0.5 * (channels[0][i] + channels[1][i]);
      return {samples: mixed, mode: "stereo_mean", warning: null};
    }
    const active = [];
    for (let c = 0; c < nCh; c += 1) if (rms[c] >= 1e-3 * maxRms) active.push(c);
    if (active.length === 1) {
      return {
        samples: channels[active[0]],
        mode: `active_channel_${active[0]}`,
        warning: `kept sole active channel ${active[0]}`
      };
    }
    const mixed = new Float32Array(ch0.length);
    for (const c of active) {
      const data = channels[c];
      for (let i = 0; i < data.length; i += 1) mixed[i] += data[i] / active.length;
    }
    let mixSq = 0;
    for (let i = 0; i < mixed.length; i += 1) mixSq += mixed[i] * mixed[i];
    const mixRms = mixed.length ? Math.sqrt(mixSq / mixed.length) : 0;
    if (mixRms < 0.707 * maxRms) {
      return {
        samples: channels[bestCh],
        mode: `phase_safe_channel_${bestCh}`,
        warning: `multi-channel phase cancellation risk; kept channel ${bestCh}`
      };
    }
    return {samples: mixed, mode: "active_mean", warning: null};
  }

  async function flushCapture() {
    if (processorNode && carry.length && audioContext) {
      const tail = new Float32Array(carry);
      const peak = carryPeak;
      carry = [];
      carryPeak = 0;
      onBatch(tail, peak, audioContext.sampleRate);
    }
    if (!workletNode) return;
    const node = workletNode;
    await new Promise(resolve => {
      const timeout = setTimeout(() => {
        if (workletFlushResolve) workletFlushResolve = null;
        resolve();
      }, 600);
      workletFlushResolve = () => {
        clearTimeout(timeout);
        workletFlushResolve = null;
        resolve();
      };
      try { node.port.postMessage({type: "flush"}); } catch (_) { workletFlushResolve(); }
    });
  }

  async function openSession() {
    resetTranscript();
    demoActive = false;
    document.querySelector(".demo-card").dataset.active = "false";
    setStatus("Starting the local engine session…", "starting");
    const response = await fetch("/api/start", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({config: ui.configSelect.value})
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok || !payload.sid) throw new Error(payload.error || `session start failed (${response.status})`);
    sid = payload.sid;
    sendChain = Promise.resolve();
    updateControls();
    const source = new EventSource(`/api/events?sid=${encodeURIComponent(sid)}`);
    eventSource = source;
    source.onmessage = message => {
      try { handleEvent(JSON.parse(message.data)); }
      catch (error) { setStatus(`Invalid server event: ${errorMessage(error)}`, "error"); }
    };
    source.onerror = async () => {
      if (eventSource !== source || !sid) return;
      const targetSid = sid;
      try {
        const response = await fetch(`/api/status?sid=${encodeURIComponent(targetSid)}`);
        if (!response.ok) throw new Error(`status failed (${response.status})`);
        const status = await response.json();
        if (eventSource !== source || sid !== targetSid) return;
        if (status.active !== targetSid) {
          await unwindSession("Event stream ended: the session is no longer active on the server.");
        } else {
          setStatus("Event stream interrupted. The browser will reconnect…");
        }
      } catch (error) {
        if (eventSource === source && sid === targetSid) {
          await unwindSession(`Event stream failed: ${errorMessage(error)}`);
        }
      }
    };
  }

  async function startMicrophone() {
    if (sid || ["starting", "live", "stopping", "demo"].includes(mode)) return;
    let sessionAttempted = false;
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("microphone capture is unavailable in this browser");
      }
      await openSession();
      sessionAttempted = true;
      if (!sid) { cleanupCapture(); return; }
      const rawConstraints = {audio: {
        echoCancellation: false, noiseSuppression: false, autoGainControl: false
      }};
      dspMode = "raw_requested";
      dspFallbackReason = null;
      channelWarning = null;
      microphone = await navigator.mediaDevices.getUserMedia(rawConstraints);
      if (!sid) { cleanupCapture(); return; }
      const context = ensureAudioContext();
      await context.resume();
      if (!sid) { cleanupCapture(); return; }
      captureSource = context.createMediaStreamSource(microphone);
      let usingWorklet = false;
      if (context.audioWorklet && window.AudioWorkletNode) {
        try {
          if (!workletLoaded) {
            await context.audioWorklet.addModule("/frost-capture.worklet.js");
            workletLoaded = true;
          }
          const batchSize = context.sampleRate === 16000 ? 1024 : Math.round(context.sampleRate * 0.064);
          workletNode = new AudioWorkletNode(context, "frost-capture", {
            numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
            processorOptions: {batchSize, targetSampleRate: 16000}
          });
          workletNode.port.onmessage = message => {
            const data = message.data;
            if (data.type === "batch") onBatch(data.samples, data.peak, data.sr);
            if (data.type === "channel_warning" && data.warning) {
              channelWarning = String(data.warning);
              setStatus(`Listening · ${context.sampleRate} Hz · ${channelWarning}`, "live");
            }
            if (data.type === "flushed" && workletFlushResolve) workletFlushResolve();
          };
          workletSink = context.createGain();
          workletSink.gain.value = 0;
          captureSource.connect(workletNode);
          workletNode.connect(workletSink);
          workletSink.connect(context.destination);
          usingWorklet = true;
        } catch (workletError) {
          dspFallbackReason = `AudioWorklet failed: ${errorMessage(workletError)}`;
          cleanupCapture();
          try {
            microphone = await navigator.mediaDevices.getUserMedia(rawConstraints);
            dspMode = "raw_scriptprocessor_fallback";
          } catch (constraintError) {
            dspMode = "browser_default_dsp_fallback";
            dspFallbackReason += `; raw DSP constraints rejected: ${errorMessage(constraintError)}`;
            microphone = await navigator.mediaDevices.getUserMedia({audio: true});
          }
          if (!sid) { cleanupCapture(); return; }
          captureSource = context.createMediaStreamSource(microphone);
        }
      }
      if (!usingWorklet) {
        if (dspMode === "raw_requested") {
          dspMode = "raw_scriptprocessor_no_worklet";
          dspFallbackReason = "AudioWorklet unavailable in browser";
        }
        processorNode = context.createScriptProcessor(4096, 1, 1);
        processorNode.onaudioprocess = event => {
          const mixed = downmixBufferToMono(event.inputBuffer);
          if (mixed.warning) channelWarning = mixed.warning;
          const samples = mixed.samples;
          for (let i = 0; i < samples.length; i += 1) {
            const mag = Math.abs(samples[i]);
            if (mag > carryPeak) carryPeak = mag;
            carry.push(samples[i]);
          }
          if (carry.length >= 2048) {
            const batch = new Float32Array(carry.splice(0, carry.length));
            const peak = carryPeak;
            carryPeak = 0;
            onBatch(batch, peak, context.sampleRate);
          }
        };
        captureSource.connect(processorNode);
        processorNode.connect(context.destination);
      }
      if (!sid) { cleanupCapture(); return; }
      const dspSuffix = dspFallbackReason ? ` · DSP ${dspMode} (${dspFallbackReason})` : ` · DSP ${dspMode}`;
      setStatus(`Listening · ${context.sampleRate} Hz · ${usingWorklet ? "AudioWorklet" : "ScriptProcessor"}${dspSuffix}`, "live");
    } catch (error) {
      const ended = sessionAttempted && !sid && mode === "done";
      cleanupCapture();
      if (ended) return;
      await unwindSession(`Microphone could not start: ${errorMessage(error)}. Choose an audio file or run the interface demo.`);
    }
  }

  async function playAudioFile() {
    if (sid || ["starting", "live", "stopping", "demo"].includes(mode)) return;
    const file = ui.fileInput.files && ui.fileInput.files[0];
    if (!file) return;
    let sessionAttempted = false;
    try {
      setStatus("Decoding the audio file…", "starting");
      const bytes = await file.arrayBuffer();
      const context = ensureAudioContext();
      await context.resume();
      const decoded = await context.decodeAudioData(bytes);
      const mixed = downmixBufferToMono(decoded);
      const samples = mixed.samples;
      channelWarning = mixed.warning;
      const sampleRate = decoded.sampleRate;
      await openSession();
      sessionAttempted = true;
      if (!sid) { cleanupCapture(); return; }
      fileSource = context.createBufferSource();
      fileSource.buffer = decoded;
      if (!ui.muteFile.checked) fileSource.connect(context.destination);
      const startAt = context.currentTime + 0.03;
      let position = 0;
      const quantum = Math.round(sampleRate * 0.32);
      const flushFileRange = target => {
        const clamped = Math.min(samples.length, Math.max(position, target));
        while (position < clamped) {
          const end = Math.min(clamped, position + quantum);
          const chunk = samples.slice(position, end);
          position = end;
          let peak = 0;
          for (let i = 0; i < chunk.length; i += 8) peak = Math.max(peak, Math.abs(chunk[i]));
          onBatch(chunk, peak, sampleRate);
        }
      };
      fileSource.onended = () => {
        if (mode !== "live") return;
        flushFileRange(samples.length);
        stopSession(false);
      };
      fileSource.start(startAt);
      const warnSuffix = channelWarning ? ` · ${channelWarning}` : "";
      setStatus(`Playing ${file.name} · ${decoded.duration.toFixed(1)} s · ${sampleRate} Hz${warnSuffix}`, "live");
      fileTimer = setInterval(() => {
        const elapsed = context.currentTime - startAt;
        flushFileRange(Math.floor((elapsed + 0.05) * sampleRate));
        if (position >= samples.length && elapsed >= decoded.duration && mode === "live") {
          stopSession(false);
        }
      }, 100);
    } catch (error) {
      const ended = sessionAttempted && !sid && mode === "done";
      stopFilePlayback(true);
      cleanupCapture();
      if (ended) return;
      await unwindSession(`Audio file could not be played: ${errorMessage(error)}`);
    }
  }

  async function stopSession(manual = true) {
    if (mode !== "live" || !sid) return;
    const targetSid = sid;
    setStatus("Finalizing the transcript…", "stopping");
    stopFilePlayback(manual);
    await flushCapture();
    cleanupCapture();
    await sendChain.catch(() => {});
    if (sid !== targetSid || !targetSid) return;
    try {
      const response = await fetch(`/api/stop?sid=${encodeURIComponent(targetSid)}`, {method: "POST"});
      if (response.status === 404) {
        finishDone();
        setStatus("Session already ended on the server.", "done");
        return;
      }
      if (!response.ok) throw new Error(`stop failed (${response.status})`);
    } catch (error) {
      if (sid === targetSid) await unwindSession(`Stop request failed: ${errorMessage(error)}`);
    }
  }

  function runDemo() {
    if (sid || ["starting", "live", "stopping", "demo"].includes(mode)) return;
    demoTimers.forEach(clearTimeout);
    demoTimers = [];
    resetTranscript();
    demoActive = true;
    document.querySelector(".demo-card").dataset.active = "true";
    setStatus("UI demo · synthetic browser events only · no ASR.", "demo");
    const base = {segment_id: "ui-demo", synthetic: true, alignment_clock: "model_clock", gate_eligible: false};
    const events = [
      {...base, event_type: "started", event_wall_s: 0},
      {...base, event_type: "words_committed", revision: 0, revisable: false,
        text: "Committed event", visible_text: "Committed event", tokens: [], event_wall_s: 0.2},
      {...base, event_type: "preview_updated", revision: 1, revisable: true,
        committed_text: "Committed event", text: "Revisable preview event", preview_text: "Revisable preview event",
        visible_text: "Committed event Revisable preview event", tokens: [], event_wall_s: 0.4},
      {...base, event_type: "segment_finalized", revision: 2, revisable: false,
        text: "Finalized event", visible_text: "Finalized event", final_token_count: 0, event_wall_s: 0.6},
      {...base, event_type: "done", event_wall_s: 0.8}
    ];
    events.forEach((event, index) => {
      demoTimers.push(setTimeout(() => handleEvent(event), index * 350));
    });
  }

  ui.micButton.addEventListener("click", startMicrophone);
  ui.stopButton.addEventListener("click", () => stopSession(true));
  ui.fileButton.addEventListener("click", playAudioFile);
  ui.fileInput.addEventListener("change", updateControls);
  ui.demoButton.addEventListener("click", runDemo);
  ui.clearLogButton.addEventListener("click", clearEventLog);
  window.addEventListener("pagehide", () => {
    if (sid) navigator.sendBeacon(`/api/stop?sid=${encodeURIComponent(sid)}`);
  });

  window.FrostDualLive = Object.freeze({
    handleEvent, startMicrophone, playAudioFile, stopSession, runDemo, downmixBufferToMono,
    getState: () => ({mode, sid, demoActive, dspMode, dspFallbackReason, channelWarning,
      committed: ui.committedText.textContent,
      preview: ui.previewText.textContent, final: ui.finalText.textContent, totalEvents})
  });
  updateControls();
})();
