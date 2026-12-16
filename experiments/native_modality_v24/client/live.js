(() => {
"use strict";

// The server owns every record, result, decision, and transaction. Only input
// drafts and transient interaction status are held in this page.
const byId = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const request = byId("request"), talk = byId("talk");
const menu = byId("machine-menu"), modal = byId("confirm-machine");
const hostIsLocal = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
const working = new Set(["thinking", "executing", "replaying", "booting"]);
const labels = {
  idle:"Ready", thinking:"Thinking", executing:"Executing", preview:"In review",
  disconnected:"Disconnected", booting:"Booting", replaying:"Replaying", error:"Error"
};
const cache = Object.create(null);
let state = null, reachable = false, closed = false, warning = "", pending = "";
let epoch = 0, timer, machineAction, point = null, capture = null;
const supportedMic = hostIsLocal && window.isSecureContext && navigator.mediaDevices?.getUserMedia
  && (window.AudioContext || window.webkitAudioContext);
const unavailable = "Voice requires a loopback connection and a browser with microphone support.";
if (!supportedMic) talk.title = unavailable;

function text(id, value) {
  const node = byId(id), str = String(value ?? "");
  if (node.textContent !== str) node.textContent = str;
}

function el(tag, value, css) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = String(value);
  if (css) node.className = css;
  return node;
}

function changed(key, value) {
  const encoded = JSON.stringify(value);
  if (cache[key] === encoded) return false;
  cache[key] = encoded;
  return true;
}

async function api(url, method, body, type, limit = 12000, controller = new AbortController()) {
  const timeout = setTimeout(() => controller.abort(), limit);
  try {
    const response = await fetch(url, {
      method, body, signal:controller.signal, mode:"same-origin", credentials:"same-origin",
      headers:type ? {"Content-Type":type} : {}, redirect:"error", cache:"no-store"
    });
    let payload;
    try {
      payload = await response.json();
    } catch {
      throw new Error("The local service did not return a valid response.");
    }
    if (!response.ok || payload.ok === false) {
      throw new Error(payload.error || "The machine rejected this change.");
    }
    return payload;
  } finally {
    clearTimeout(timeout);
  }
}

// A stale poll cannot repaint a previously cancelled proposal. Commands are
// never retried automatically, even if a response was lost.
async function poll() {
  const ticket = epoch;
  if (closed) return;
  try {
    const snapshot = await api("/state", "GET", undefined, undefined, 4000);
    if (ticket !== epoch || closed) return;
    if (!Number.isInteger(snapshot.revision)) throw new Error("No valid machine revision.");
    state = snapshot;
    reachable = true;
    render();
  } catch {
    if (ticket === epoch && !closed) {
      reachable = false;
      controls();
    }
  } finally {
    if (ticket === epoch && !closed) timer = setTimeout(poll, reachable ? 200 : 1000);
  }
}

async function act(op, extra = {}) {
  if (!reachable || !state || closed || (pending && op !== "cancel")) return false;
  if (pending === "cancel") return false;
  const ticket = ++epoch;
  clearTimeout(timer);
  pending = op;
  warning = "";
  const data = {op, ...extra};
  if (!["cancel", "shutdown"].includes(op)) data.revision = state.revision;
  if (["confirm", "cancel"].includes(op)) data.tx = state.tx;
  controls();
  // Refresh while the operation is still being processed so construction
  // remains visible even if the server waits to acknowledge an action.
  if (!["restart", "shutdown"].includes(op)) timer = setTimeout(poll, 180);
  try {
    await api("/action", "POST", JSON.stringify(data), "application/json", 60000);
    if (ticket !== epoch) return false;
    if (op === "replay") document.body.dataset.replayed = "true";
    if (op === "point") point = extra.position;
    if (["cancel", "ask", "restart", "disconnect"].includes(op)) point = null;
    if (op === "shutdown") closed = true;
    return true;
  } catch (error) {
    if (ticket === epoch) warning = error.message || "Action interrupted. Check the current revision.";
    return false;
  } finally {
    if (ticket === epoch) {
      ++epoch;
      clearTimeout(timer);
      const refresh = epoch;
      if (!closed) await poll();
      if (epoch === refresh) {
        pending = "";
        controls();
      }
    }
  }
}

function controls() {
  const s = state || {}, active = working.has(s.status);
  const ready = reachable && !closed && !!state;
  document.body.dataset.ready = String(ready);
  document.body.dataset.busy = String(active || !!pending || !!capture);
  if (s.status === "replaying") document.body.dataset.replayed = "true";
  const locked = !ready || !!pending || !!capture;
  const askable = !!s.connected && !s.preview && !active && !(s.mode === "private" && s.remaining === 0);
  const replay = s.mode === "replay" && !s.connected;
  const busy = active || !!pending || !!capture;
  const lockRecords = locked || active || !!s.preview;
  let status = labels[s.status] || "Waiting";
  if (pending) status = ({
    cancel:"Interrupting", ask:"Sending", restart:"Restarting", shutdown:"Shutting down",
    connect:"Connecting", replay:"Replaying"
  })[pending] || "Updating";
  if (pending && active && pending !== "cancel" && pending !== "shutdown") status = labels[s.status];
  if (capture) status = capture.status;
  if (!reachable) status = "Reconnecting";
  if (closed) status = "Stopped";
  text("status", status);
  byId("state").className = "line " + (!ready || s.status === "error" ? "fault" : busy ? "busy" : "online");
  text("link-text", closed ? "Machine off" : !ready ? "Machine unavailable"
    : s.connected ? "Model connected" : "Model disconnected");
  byId("link").className = "line" + (ready && s.connected ? " online" : "");
  text("connection", s.connected ? "Disconnect" : "Connect");
  byId("connection").disabled = locked || (!s.connected && active);
  const stopped = closed ? "Reflex has shut down. You can close this tab."
    : !ready ? "Waiting for the local machine. Last known values are read-only." : "";
  const message = stopped || warning || s.error || (s.timerError ? "Timer fault " + s.timerError : "");
  text("alert", message);
  byId("alert").hidden = !message;
  byId("begin").disabled = locked || active || !!s.preview;
  byId("begin").hidden = replay;
  byId("begin").firstChild.nodeValue = s.connected ? "Write a request" : "Connect model";
  text("empty-note", replay ? "Play the recorded session to see this workspace take shape."
    : s.connected ? "Describe what you want to build in the conversation."
    : "Connect a model to start a new conversation.");
  const inReview = !!s.preview && s.status === "preview";
  byId("review").hidden = !inReview;
  byId("draft").hidden = !s.preview;
  byId("replay").hidden = !replay;
  byId("composer").hidden = replay;
  request.disabled = !ready || !s.connected || !!capture;
  request.placeholder = s.connected ? "Describe a change…" : "Connect a model to send a request";
  byId("send").disabled = locked || !askable || !request.value.trim();
  talk.disabled = !capture && (!supportedMic || locked || !askable);
  talk.setAttribute("aria-pressed", String(!!capture));
  talk.lastElementChild.textContent = capture ? capture.status : "Hold to talk";
  byId("add").disabled = lockRecords || !s.columns?.length;
  byId("clear").disabled = locked || active;
  for (const b of all("[data-op]")) {
    switch (b.dataset.op) {
      case "cancel":
        b.disabled = !ready || pending === "cancel" || !(active || s.preview || capture || ["ask","replay"].includes(pending));
        break;
      case "confirm": b.disabled = locked || !inReview; break;
      case "undo": b.disabled = lockRecords || !s.canUndo; break;
      case "invoke": b.disabled = lockRecords || !s.program?.length; break;
      case "restart": case "shutdown": b.disabled = locked; break;
      default: b.disabled = locked || active;
    }
  }
  for (const node of all("#fields input")) node.disabled = lockRecords;
  for (const node of all("[data-position], [data-column]")) node.disabled = locked || active;
  text("hint", capture ? "Release to review" : s.mode === "private" ? s.remaining + " of 5 left"
    : replay ? "Recorded decisions" : s.connected ? "Enter to send" : "Local execution");
  if (capture && (!askable || !ready)) finishVoice(true);
}

function showRecords(s) {
  const columns = s.columns || [], rows = s.rows || [], chosen = new Set(s.selected || []);
  // Preserve typed entries across polls, updates and pointing. A changed
  // field identity or type cannot inherit another field's value.
  if (changed("schema", columns.map(c => [c.id, c.name, c.type]))) {
    const values = new Map(all("#fields input").map(n => [n.dataset.key, n.value]));
    const header = el("tr"), fields = el("tr");
    header.append(el("th", "#"));
    fields.append(el("th", "+"));
    for (const col of columns) {
      const th = el("th"), cell = el("td"), b = el("button", col.name), input = el("input");
      b.type = "button";
      b.dataset.column = col.id;
      b.append(el("span", col.type + " · #" + col.id));
      b.addEventListener("click", () => {
        const ids = new Set(state.selected || []);
        if (ids.has(col.id)) ids.delete(col.id); else ids.add(col.id);
        act("select", {ids:[...ids]});
      });
      th.scope = "col";
      th.append(b);
      header.append(th);
      input.dataset.key = col.id + "/" + col.type;
      input.type = col.type === "date" ? "date" : col.type === "number" ? "number" : "text";
      if (input.type === "number") {
        input.step = "1";
        input.min = "-2147483648";
        input.max = "2147483647";
      }
      input.value = values.get(input.dataset.key) || "";
      input.placeholder = col.name;
      input.setAttribute("aria-label", col.name);
      if (col.type === "text") input.maxLength = 16;
      input.required = true;
      input.autocomplete = "off";
      cell.append(input);
      fields.append(cell);
    }
    byId("columns").replaceChildren(header);
    byId("fields").replaceChildren(fields);
  }
  if (changed("rows", [rows, columns.map(c => c.id)])) {
    const frag = document.createDocumentFragment();
    rows.forEach((values, i) => {
      const row = el("tr");
      row.append(el("th", i + 1));
      columns.forEach((col, j) => row.append(el("td", values[j] ?? "", col.type === "number" ? "number" : "")));
      frag.append(row);
    });
    byId("rows").replaceChildren(frag);
  }
  for (const row of all("table tr")) {
    columns.forEach((c, i) => {
      const cell = row.children[i+1];
      cell.classList.toggle("picked", chosen.has(c.id));
      if (cell.firstChild?.nodeName === "BUTTON") cell.firstChild.setAttribute("aria-pressed", String(chosen.has(c.id)));
    });
  }
  text("count", rows.length + (rows.length === 1 ? " row" : " rows"));
  byId("records").hidden = !columns.length;
  const references = [...chosen].map(id => (columns.find(c => c.id === id)?.name || "Column") + " #" + id);
  if (point !== null) references.push(["Left","Center","Right"][point]);
  text("targets", references.join(" · "));
  byId("context").hidden = !references.length;
  byId("clear").hidden = !chosen.size;
}

function render() {
  const s = state;
  const replay = s.mode === "replay" && !s.connected;
  text("mode", replay ? "Replay" : s.mode === "private" ? "Private" : s.connected ? "Live" : "Offline");
  byId("mode").classList.toggle("recorded", replay);
  let note = replay ? "Recorded actions · No live model. New rows run on the machine."
    : s.mode === "private" ? "Private evaluation · Only submitted requests count toward the five."
    : !s.connected ? "The model is disconnected. Installed programs can still run." : "";
  text("notice", note);
  byId("notice").hidden = !note;
  byId("notice").classList.toggle("replay", replay);
  text("version", "Workspace / Rev " + String(s.revision).padStart(2, "0"));
  text("title", s.title || "Untitled workspace");
  const content = !!s.columns?.length || s.result != null || !!s.program?.length;
  byId("objects").hidden = !content;
  byId("empty").hidden = content;
  showRecords(s);
  for (const b of all("[data-position]")) {
    const index = Number(b.dataset.position);
    b.hidden = s.result != null && s.position === index;
    b.setAttribute("aria-pressed", String(point === index));
  }
  const card = byId("result-card");
  card.hidden = s.result == null;
  card.className = (["left","center","right"][s.position] || "left") + (s.red ? " red" : "") + (s.size === 2 ? " large" : "");
  text("result", s.result);
  const timerLabel = s.period ? "Every " + s.period + "s · " + s.ticks + " runs" : "Timer";
  text("trigger", ["Manual run","On new record",timerLabel][s.event] ?? "Event " + s.event);
  byId("program-panel").hidden = !s.program?.length;
  text("length", s.program?.length || 0);
  if (changed("program", [s.program, s.tape])) {
    byId("program").replaceChildren(...(s.program || []).map((name, i) => {
      const row = s.tape?.[i];
      return el("li", Array.isArray(row) ? "[" + row.join(", ") + "]  " + name : name);
    }));
  }

  const history = byId("history");
  const follow = history.scrollHeight - history.scrollTop - history.clientHeight < 60;
  const messages = s.messages || [], steps = s.steps || [];
  const newMessages = changed("messages", messages);
  const newSteps = changed("steps", [s.tx, steps]);
  byId("intro").hidden = messages.length > 0;
  text("help", replay ? "Follow each decision as the machine replays it."
    : "Describe the data you need and what should happen when it changes.");
  if (newMessages) {
    const nodes = messages.map(m => {
      const role = ["user","system"].includes(m.role) ? m.role : "assistant";
      const node = el("section", undefined, role);
      node.append(el("h3", {user:"You",assistant:"Reflex",system:"Machine"}[role]), el("p", m.text));
      return node;
    });
    byId("messages").replaceChildren(...nodes);
  }
  if (newSteps) {
    const trace = byId("trace"), list = byId("steps");
    trace.hidden = !steps.length;
    if (steps.length && trace.dataset.tx !== String(s.tx)) {
      trace.open = true;
      trace.dataset.tx = String(s.tx);
    }
    text("activity", steps.length + (steps.length === 1 ? " operation" : " operations"));
    list.replaceChildren(...steps.map(step => el("li", step)));
    list.scrollTop = list.scrollHeight;
  }
  controls();
  if (follow && (newMessages || newSteps)) history.scrollTop = history.scrollHeight;
}

byId("entry").addEventListener("submit", async event => {
  event.preventDefault();
  if (byId("add").disabled) return;
  const draft = all("#fields input");
  if (await act("append", {values:draft.map(n => n.value)})) {
    draft.forEach(n => n.value = "");
    draft[0]?.focus();
    const area = document.querySelector(".scroll");
    area.scrollTop = area.scrollHeight;
  }
});
byId("composer").addEventListener("submit", async event => {
  event.preventDefault();
  if (byId("send").disabled) return;
  const original = request.value;
  if (await act("ask", {text:original.trim()}) && original === request.value) request.value = "";
  controls();
});
request.addEventListener("input", controls);
request.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId("composer").requestSubmit();
  }
});
byId("connection").onclick = () => act(state.connected ? "disconnect" : "connect");
byId("begin").onclick = () => state.connected ? request.focus() : act("connect");
byId("clear").onclick = () => act("select", {ids:[]});
for (const b of all("[data-position]")) b.onclick = () => act("point", {position:Number(b.dataset.position)});
for (const b of all("[data-op]")) {
  b.addEventListener("click", () => {
    const op = b.dataset.op;
    if (op === "cancel" && capture) return finishVoice(true);
    if (op === "restart" || op === "shutdown") {
      menu.open = false;
      machineAction = op;
      const label = op === "restart" ? "Cold restart" : "Shut down";
      text("question", label + " this machine?");
      text("proceed", label);
      modal.returnValue = "";
      modal.showModal();
    } else act(op);
  });
}
modal.addEventListener("close", () => {
  if (modal.returnValue === "yes") act(machineAction);
});
document.addEventListener("click", e => {
  if (!menu.contains(e.target)) menu.open = false;
});
document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || modal.open) return;
  if (capture) finishVoice(true);
  else if (menu.open) menu.open = false;
  else if (!byId("cancel").disabled) act("cancel");
});

// Speech is deliberately a separate draft step. The machine can only receive
// the transcript after the user checks it and explicitly submits the form.
function wav(chunks, rate) {
  const samples = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
  let index = 0;
  for (const part of chunks) { samples.set(part, index); index += part.length; }
  const factor = rate / 16000, count = Math.floor(samples.length / factor);
  if (count < 1600) throw new Error("Hold the microphone button while speaking.");
  const view = new DataView(new ArrayBuffer(44 + count * 2));
  function tag(offset, str) {
    for (let n = 0; n < str.length; n++) view.setUint8(offset+n, str.charCodeAt(n));
  }
  tag(0,"RIFF"); tag(8,"WAVE"); tag(12,"fmt "); tag(36,"data");
  const u32 = (offset, x) => view.setUint32(offset, x, true);
  const u16 = (offset, x) => view.setUint16(offset, x, true);
  u32(4,36+count*2); u32(16,16); u16(20,1); u16(22,1);
  u32(24,16000); u32(28,32000); u16(32,2); u16(34,16); u32(40,count*2);
  for (let i=0; i<count; i++) {
    const begin = Math.floor(i*factor), end = Math.max(begin+1, Math.floor((i+1)*factor));
    let sum = 0;
    for (let j=begin; j<end; j++) sum += samples[j];
    const value = Math.max(-1, Math.min(1, sum / (end-begin)));
    view.setInt16(44+2*i, Math.round(value * (value < 0 ? 32768 : 32767)), true);
  }
  return view.buffer;
}

function releaseDevice(take) {
  clearTimeout(take.timeout);
  if (take.node) { take.node.onaudioprocess = null; take.node.disconnect(); }
  take.stream?.getTracks().forEach(track => track.stop());
  if (take.ctx && take.ctx.state !== "closed") take.ctx.close().catch(() => {});
}

async function beginVoice() {
  if (capture || !supportedMic || talk.disabled || !hostIsLocal) return;
  const take = {status:"Starting mic", chunks:[], controller:new AbortController()};
  capture = take;
  warning = "";
  controls();
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    take.ctx = new Ctx({sampleRate:16000});
    const resume = take.ctx.resume().catch(() => undefined);
    take.stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,
      echoCancellation:false,noiseSuppression:false,autoGainControl:false},video:false});
    if (take !== capture) return releaseDevice(take);
    await resume;
    if (take !== capture) return releaseDevice(take);
    take.node = take.ctx.createScriptProcessor(2048,1,1);
    take.node.onaudioprocess = event => {
      if (take === capture) take.chunks.push(event.inputBuffer.getChannelData(0).slice());
    };
    take.ctx.createMediaStreamSource(take.stream).connect(take.node);
    take.node.connect(take.ctx.destination);
    take.timeout = setTimeout(() => finishVoice(false), 20000);
    take.status = "Listening";
    controls();
  } catch (error) {
    if (take === capture) {
      warning = error.message || "Microphone unavailable.";
      finishVoice(true);
    } else releaseDevice(take);
  }
}

async function finishVoice(discard) {
  const take = capture;
  if (!take) return;
  if (discard || !take.node) {
    capture = null;
    take.controller.abort();
    releaseDevice(take);
    controls();
    return;
  }
  if (take.status !== "Listening") return;
  const rate = take.ctx.sampleRate;
  releaseDevice(take);
  take.status = "Transcribing";
  controls();
  try {
    const audio = wav(take.chunks,rate);
    const result = await api("/voice", "POST", audio, "audio/wav", 30000, take.controller);
    if (take !== capture) return;
    if (!result.text?.trim()) throw new Error("No speech detected. Try again.");
    request.value = [request.value.trim(), result.text.trim()].filter(Boolean).join(" ");
  } catch (error) {
    if (take === capture) warning = error.message || "Transcription failed.";
  } finally {
    if (take === capture) {
      capture = null;
      controls();
      request.focus();
    }
  }
}

talk.addEventListener("pointerdown", event => {
  if (event.button !== 0 || !event.isPrimary) return;
  event.preventDefault();
  talk.setPointerCapture(event.pointerId);
  beginVoice();
});
talk.addEventListener("pointerup", () => finishVoice(false));
talk.addEventListener("pointercancel", () => finishVoice(true));
talk.addEventListener("contextmenu", event => event.preventDefault());
talk.addEventListener("keydown", event => {
  if (event.key === " " || event.key === "Enter") {
    event.preventDefault();
    if (!event.repeat) beginVoice();
  }
});
talk.addEventListener("keyup", event => {
  if (event.key === " " || event.key === "Enter") {
    event.preventDefault();
    finishVoice(false);
  }
});
window.addEventListener("blur", () => finishVoice(true));
window.addEventListener("pagehide", () => finishVoice(true));
document.addEventListener("visibilitychange", () => {
  if (document.hidden) finishVoice(true);
});
controls();
poll();
})();
