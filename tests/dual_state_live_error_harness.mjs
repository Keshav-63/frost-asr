import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const source = fs.readFileSync(path.join(root, "web_ui", "dual_state_live.js"), "utf8");

function response(status, payload = {}) {
  return {ok: status >= 200 && status < 300, status, json: async () => payload};
}

function makeElement(tag = "div", id = "") {
  return {
    tagName: tag.toUpperCase(), id, children: [], dataset: {}, style: {}, attributes: {},
    disabled: false, hidden: false, textContent: "", files: [], checked: false, listeners: {},
    parentNode: null, scrollTop: 0, scrollHeight: 0,
    classList: {add() {}, remove() {}, toggle() {}},
    setAttribute(name, value) { this.attributes[name] = String(value); },
    addEventListener(type, listener) { this.listeners[type] = listener; },
    appendChild(child) { child.parentNode = this; this.children.push(child); return child; },
    append(...children) { children.forEach(child => this.appendChild(child)); },
    remove() {
      if (!this.parentNode) return;
      const index = this.parentNode.children.indexOf(this);
      if (index >= 0) this.parentNode.children.splice(index, 1);
      this.parentNode = null;
    },
    replaceChildren(...children) { this.children = []; children.forEach(child => this.appendChild(child)); },
    get firstElementChild() { return this.children[0] || null; }
  };
}

function setup(options = {}) {
  const all = [];
  const ids = [
    "status", "statusText", "sessionLabel", "streamState", "micButton", "stopButton", "configSelect",
    "fileInput", "fileButton", "muteFile", "demoButton", "demoNotice", "committedText",
    "previewText", "finalText", "finalBadge", "transcriptText", "emptyState",
    "transcriptDisplay", "audioTime", "eventCount", "tokenCount", "eventLog",
    "clearLogButton", "levelFill", "audioLevel"
  ];
  const byId = new Map(ids.map(id => {
    const element = makeElement("div", id);
    all.push(element);
    return [id, element];
  }));
  byId.get("configSelect").value = "Q8A6_DEVL_utt";
  const empty = makeElement("li", "eventEmpty");
  all.push(empty);
  byId.get("eventLog").appendChild(empty);
  const demoCard = makeElement("section");
  const document = {
    getElementById: id => all.find(element => element.id === id) || null,
    createElement: tag => { const element = makeElement(tag); all.push(element); return element; },
    querySelector: selector => selector === ".demo-card" ? demoCard : null
  };
  const eventSources = [];
  class FakeEventSource {
    constructor(url) { this.url = url; this.closed = false; eventSources.push(this); }
    close() { this.closed = true; }
    emit(event) { if (this.onmessage) this.onmessage({data: JSON.stringify(event)}); }
  }
  const worklets = [];
  class FakeWorkletNode {
    constructor() {
      this.disconnected = false;
      this.port = {
        onmessage: null,
        postMessage: message => {
          if (message.type === "flush") queueMicrotask(() => this.port.onmessage?.({data: {type: "flushed"}}));
        }
      };
      worklets.push(this);
    }
    connect() {}
    disconnect() { this.disconnected = true; }
  }
  const bufferSources = [];
  class FakeAudioContext {
    constructor() {
      this.sampleRate = 16000;
      this.currentTime = 1;
      this.state = "running";
      this.destination = {};
      this.audioWorklet = {addModule: async () => {}};
    }
    async resume() { this.state = "running"; }
    createMediaStreamSource() { return {connect() {}, disconnect() {}}; }
    createGain() { return {gain: {value: 1}, connect() {}, disconnect() {}}; }
    createScriptProcessor() { return {connect() {}, disconnect() {}, onaudioprocess: null}; }
    createBufferSource() {
      const source = {
        stopped: false, disconnected: false, onended: null, buffer: null,
        connect() {}, disconnect() { this.disconnected = true; },
        start() {}, stop() { this.stopped = true; }
      };
      bufferSources.push(source);
      return source;
    }
    async decodeAudioData() {
      return {duration: 0.1, sampleRate: 16000, getChannelData: () => new Float32Array(1600)};
    }
  }
  const microphoneTracks = [];
  const stream = () => {
    const track = {stopped: false, stop() { this.stopped = true; }};
    microphoneTracks.push(track);
    return {getTracks: () => [track]};
  };
  const mediaDevices = options.noMedia ? null : {
    getUserMedia: options.getUserMedia || (async () => stream())
  };
  const calls = [];
  const defaultFetch = async (url, init = {}) => {
    if (url === "/api/start") return response(200, {sid: "session-1"});
    if (url.startsWith("/api/audio")) return response(200, {queued: 1});
    if (url.startsWith("/api/stop")) return response(200, {ok: true});
    if (url.startsWith("/api/status")) return response(200, {active: "session-1", mine: true});
    throw new Error(`unexpected fetch ${url}`);
  };
  const fetch = options.fetch || defaultFetch;
  const context = vm.createContext({
    console, document, EventSource: FakeEventSource, AudioContext: FakeAudioContext,
    AudioWorkletNode: FakeWorkletNode, setTimeout, clearTimeout, setInterval, clearInterval,
    setImmediate, queueMicrotask,
    DOMException, encodeURIComponent,
    navigator: {mediaDevices, sendBeacon: () => true},
    fetch: async (url, init = {}) => {
      calls.push({url, init});
      return fetch(url, init, {eventSources, response});
    }
  });
  context.window = context;
  context.addEventListener = () => {};
  vm.runInContext(source, context, {filename: "dual_state_live.js"});
  return {
    api: context.FrostDualLive, byId, eventSources, worklets, bufferSources,
    microphoneTracks, calls, context
  };
}

async function flush() {
  for (let index = 0; index < 8; index += 1) await new Promise(resolve => setImmediate(resolve));
}

function emitBatch(env) {
  env.worklets[0].port.onmessage?.({data: {
    type: "batch", samples: new Float32Array(128), peak: 0.2, sr: 16000
  }});
}

test("audio upload failure unwinds capture and restores controls", async () => {
  const env = setup({fetch: async (url, init) => {
    if (url === "/api/start") return response(200, {sid: "session-1"});
    if (url.startsWith("/api/audio")) return response(500, {error: "upload failed"});
    if (url.startsWith("/api/stop")) return response(200, {ok: true});
    if (url.startsWith("/api/status")) return response(200, {active: null, mine: false});
    throw new Error(`unexpected ${url}`);
  }});
  await env.api.startMicrophone();
  emitBatch(env);
  await flush();
  assert.equal(env.api.getState().sid, null);
  assert.equal(env.api.getState().mode, "error");
  assert.equal(env.microphoneTracks[0].stopped, true);
  assert.equal(env.byId.get("micButton").disabled, false);
  assert.equal(env.eventSources[0].closed, true);
  assert.equal(env.calls.filter(call => call.url.startsWith("/api/stop")).length, 1);
  const uploads = env.calls.filter(call => call.url.startsWith("/api/audio")).length;
  emitBatch(env);
  await flush();
  assert.equal(env.calls.filter(call => call.url.startsWith("/api/audio")).length, uploads);
});

test("stop failure unwinds instead of locking the page", async () => {
  const env = setup({fetch: async url => {
    if (url === "/api/start") return response(200, {sid: "session-1"});
    if (url.startsWith("/api/stop")) return response(500, {error: "stop failed"});
    if (url.startsWith("/api/audio")) return response(200, {});
    throw new Error(`unexpected ${url}`);
  }});
  await env.api.startMicrophone();
  await env.api.stopSession();
  assert.equal(env.api.getState().sid, null);
  assert.equal(env.api.getState().mode, "error");
  assert.equal(env.microphoneTracks[0].stopped, true);
  assert.equal(env.byId.get("micButton").disabled, false);
  assert.match(env.byId.get("statusText").textContent, /Stop request failed/);
});

test("late done is not overwritten by a rejected stop response", async () => {
  const env = setup({fetch: async (url, init, extra) => {
    if (url === "/api/start") return response(200, {sid: "session-1"});
    if (url.startsWith("/api/audio")) return response(200, {});
    if (url.startsWith("/api/stop")) {
      extra.eventSources[0].emit({event_type: "done"});
      return response(500, {error: "late failure"});
    }
    throw new Error(`unexpected ${url}`);
  }});
  await env.api.startMicrophone();
  await env.api.stopSession();
  assert.equal(env.api.getState().mode, "done");
  assert.equal(env.api.getState().sid, null);
  assert.doesNotMatch(env.byId.get("statusText").textContent, /Stop request failed/);
});

test("slow microphone permission cannot resurrect a finished session", async () => {
  let resolveMicrophone;
  const pending = new Promise(resolve => { resolveMicrophone = resolve; });
  const env = setup({getUserMedia: () => pending});
  const start = env.api.startMicrophone();
  await flush();
  env.eventSources[0].emit({event_type: "done"});
  const track = {stopped: false, stop() { this.stopped = true; }};
  resolveMicrophone({getTracks: () => [track]});
  await start;
  assert.equal(env.api.getState().mode, "done");
  assert.equal(env.api.getState().sid, null);
  assert.equal(track.stopped, true);
  assert.equal(env.byId.get("micButton").disabled, false);
});

test("done stops and disconnects audible file playback", async () => {
  const env = setup();
  env.byId.get("fileInput").files = [{name: "test.wav", arrayBuffer: async () => new ArrayBuffer(8)}];
  await env.api.playAudioFile();
  assert.equal(env.bufferSources.length, 1);
  env.eventSources[0].emit({event_type: "done"});
  assert.equal(env.bufferSources[0].stopped, true);
  assert.equal(env.bufferSources[0].disconnected, true);
});

test("EventSource loss probes status and unwinds an inactive session", async () => {
  const env = setup({fetch: async url => {
    if (url === "/api/start") return response(200, {sid: "session-1"});
    if (url.startsWith("/api/status")) return response(200, {active: null, mine: false});
    if (url.startsWith("/api/stop")) return response(404, {error: "already ended"});
    if (url.startsWith("/api/audio")) return response(200, {});
    throw new Error(`unexpected ${url}`);
  }});
  await env.api.startMicrophone();
  env.eventSources[0].onerror();
  await flush();
  assert.equal(env.api.getState().sid, null);
  assert.equal(env.microphoneTracks[0].stopped, true);
  assert.doesNotMatch(env.byId.get("statusText").textContent, /will reconnect/);
  assert.equal(env.byId.get("micButton").disabled, false);
});

test("missing microphone support is rejected before starting a backend session", async () => {
  const env = setup({noMedia: true});
  await env.api.startMicrophone();
  assert.equal(env.calls.filter(call => call.url === "/api/start").length, 0);
  assert.equal(env.api.getState().mode, "error");
  assert.equal(env.byId.get("micButton").disabled, false);
});

test("AudioWorklet fallback keeps raw DSP constraints and records fallback metadata", async () => {
  const constraintsSeen = [];
  const env = setup({getUserMedia: async c => {
    constraintsSeen.push(c);
    return {getTracks: () => [{stopped: false, stop() { this.stopped = true; }}]};
  }});
  env.context.AudioWorkletNode = function FailingWorklet() { throw new Error("worklet boom"); };
  await env.api.startMicrophone();
  assert.equal(constraintsSeen.length, 2);
  const expectedRaw = {audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false}};
  assert.deepEqual(JSON.parse(JSON.stringify(constraintsSeen[0])), expectedRaw);
  assert.deepEqual(JSON.parse(JSON.stringify(constraintsSeen[1])), expectedRaw);
  assert.equal(env.api.getState().dspMode, "raw_scriptprocessor_fallback");
  assert.match(env.api.getState().dspFallbackReason, /worklet boom/);
  assert.match(env.byId.get("statusText").textContent, /DSP raw_scriptprocessor_fallback/);
});

test("downmixBufferToMono preserves L-only, R-only, anti-phase, and identical stereo", () => {
  const env = setup();
  const n = 800;
  const sig = new Float32Array(n);
  const neg = new Float32Array(n);
  const zero = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    sig[i] = 0.4 * Math.sin(2 * Math.PI * 440 * i / 16000);
    neg[i] = -sig[i];
  }
  const rmsDb = arr => {
    let s = 0;
    for (let i = 0; i < arr.length; i += 1) s += arr[i] * arr[i];
    return 20 * Math.log10(Math.max(Math.sqrt(s / arr.length), 1e-12));
  };
  const ref = rmsDb(sig);
  for (const [label, chs, expectWarn] of [
    ["L-only", [sig, zero], true],
    ["R-only", [zero, sig], true],
    ["anti-phase", [sig, neg], true],
    ["identical", [sig, sig], false],
  ]) {
    const out = env.api.downmixBufferToMono({
      numberOfChannels: 2,
      getChannelData: i => chs[i],
    });
    assert.ok(Math.abs(rmsDb(out.samples) - ref) <= 0.1, `${label} lost >0.1 dB`);
    assert.equal(Boolean(out.warning), expectWarn, label);
  }
});

test("fileSource.onended flushes 100% of remaining samples before stop", async () => {
  let uploadedBytes = 0;
  const env = setup({fetch: async url => {
    if (url === "/api/start") return response(200, {sid: "session-1"});
    if (url.startsWith("/api/audio")) {
      return response(200, {queued: 1});
    }
    if (url.startsWith("/api/stop")) return response(200, {ok: true});
    throw new Error(`unexpected ${url}`);
  }});
  env.byId.get("fileInput").files = [{name: "tail.wav", arrayBuffer: async () => new ArrayBuffer(8)}];
  await env.api.playAudioFile();
  env.bufferSources[0].onended();
  await flush();
  for (const call of env.calls) {
    if (call.url.startsWith("/api/audio")) uploadedBytes += call.init.body.byteLength;
  }
  assert.equal(uploadedBytes, 1600 * 2);
});

test("microphone defaults to DEVL and locks then restores the mode selector", async () => {
  const env = setup({fetch: async (url, init, extra) => {
    if (url === "/api/start") return response(200, {sid: "session-1"});
    if (url.startsWith("/api/audio")) return response(200, {queued: 1});
    if (url.startsWith("/api/stop")) {
      extra.eventSources[0].emit({event_type: "done"});
      return response(200, {ok: true});
    }
    throw new Error(`unexpected ${url}`);
  }});
  const selector = env.byId.get("configSelect");
  assert.equal(selector.value, "Q8A6_DEVL_utt");
  await env.api.startMicrophone();
  try {
    const start = env.calls.find(call => call.url === "/api/start");
    assert.equal(JSON.parse(start.init.body).config, "Q8A6_DEVL_utt");
    assert.equal(selector.disabled, true);
    await env.api.stopSession();
    await flush();
    assert.equal(env.api.getState().sid, null);
    assert.equal(selector.disabled, false);
  } finally {
    if (env.api.getState().sid) env.eventSources[0].emit({event_type: "done"});
    await flush();
  }
});

test("file sessions honor the selected fast-preview mode", async () => {
  const env = setup();
  const selector = env.byId.get("configSelect");
  selector.value = "Q8A6_dual_preview";
  env.byId.get("fileInput").files = [{name: "mode.wav", arrayBuffer: async () => new ArrayBuffer(8)}];
  await env.api.playAudioFile();
  try {
    const start = env.calls.find(call => call.url === "/api/start");
    assert.equal(JSON.parse(start.init.body).config, "Q8A6_dual_preview");
    assert.equal(selector.disabled, true);
    env.eventSources[0].emit({event_type: "done"});
    await flush();
    assert.equal(selector.disabled, false);
  } finally {
    if (env.api.getState().sid) env.eventSources[0].emit({event_type: "done"});
    await flush();
  }
});

test("synthetic demo locks the selector without starting ASR", async () => {
  const env = setup();
  const selector = env.byId.get("configSelect");
  env.api.runDemo();
  assert.equal(selector.disabled, true);
  assert.equal(env.calls.filter(call => call.url === "/api/start").length, 0);
  await new Promise(resolve => setTimeout(resolve, 1500));
  assert.equal(env.calls.filter(call => call.url === "/api/start").length, 0);
  assert.equal(selector.disabled, false);
});
