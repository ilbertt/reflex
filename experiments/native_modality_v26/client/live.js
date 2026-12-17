"use strict";
const find = (id) => document.getElementById(id);
const inspector = document.body.classList.contains("engineering");
const input = document.querySelector("textarea");
const node = (tag, text, cls = "") => {
  const el = document.createElement(tag);
  el.className = cls;
  el.textContent = text;
  return el;
};
let state, frozen = false, fault = "", poll, sequence = 0;
const cache = new Map();
function changed(key, value) {
  const next = JSON.stringify(value);
  if (cache.get(key) === next) return false;
  cache.set(key, next);
  return true;
}
async function update() {
  clearTimeout(poll);
  const seq = ++sequence;
  try {
    const response = await fetch("/state", {signal: AbortSignal.timeout(6000)});
    if (!response.ok) throw new Error();
    const next = await response.json();
    if (seq !== sequence || frozen) return;
    state = next;
    find("warning").textContent = fault || state.error;
    find("connection").classList.toggle("online", state.connected);
    find("connection").textContent = state.connected ? state.fixture ? "Scripted test" : "Connected" :
      state.status === "connecting" ? "Connecting…" : "Offline";
    if (inspector) inspect(); else render();
  } catch {
    if (seq !== sequence || frozen) return;
    find("connection").textContent = "Unavailable";
    find("warning").textContent = "Waiting for the local machine. Values shown are from the last connection.";
    document.querySelectorAll("button").forEach(button => button.disabled = true);
    cache.clear();
  } finally {
    if (!frozen && seq === sequence) poll = setTimeout(update, state?.status === "idle" ? 1400 : 360);
  }
}
async function act(op, extra = {}) {
  if (frozen || !state) return false;
  fault = "";
  const data = {op, base: state.workspace.revision, ...extra};
  try {
    const result = await fetch("/action", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(data), signal:AbortSignal.timeout(30000)});
    if (!result.ok) throw new Error();
    if (op === "shutdown") {
      frozen = true;
      clearTimeout(poll);
      find("connection").textContent = "Shut down";
      document.querySelectorAll("button").forEach(b => b.disabled = true);
      find("warning").textContent = "You can close this tab.";
    } else await update();
    return true;
  } catch {
    fault = "I couldn’t confirm that action. Check the latest saved information before trying again.";
    await update();
    return false;
  }
}
function inspect() {
  const s = state;
  find("summary").textContent = `${s.calls} scoring calls in recent history · ${s.events} pending events · ${s.status}`;
  find("state").textContent = JSON.stringify({workspace:s.workspace, workers:s.workers,
    capacity:s.capacity, activity:s.activity, deliveries:s.deliveries}, null, 2);
  find("capacity").value = String(s.capacity);
  find("user").value = s.activity;
  if (!changed("trace", s.trace)) return;
  const labels = {decision:s.fixture ? "Fixture choice" : "Neural choice", guest:"Guest execution", validation:"Validation",
    observation:"Observation", wake:"Event", materialized:"Installed behavior", rejected:"Refusal", reaction:"Response"};
  const content = s.trace.slice().reverse().map(e => {
    const section = node("details", "", e.kind);
    const choice = e.kind === "decision" ? e.labels[e.alternatives.indexOf(e.selected)] : "";
    const caption = [labels[e.kind] || e.kind, choice, e.effect, e.event, e.category, e.escalation && "Escalation",
      e.elapsed_ms != null && `${e.elapsed_ms.toFixed(1)} ms`].filter(Boolean).join(" · ");
    section.append(node("summary", caption), node("pre", JSON.stringify(e, null, 2)));
    return section;
  });
  if (!content.length) content.push(node("p", "No transitions yet. Decisions and guest receipts will appear here."));
  find("events").replaceChildren(...content);
}
function button(text, op, extra, cls) {
  const b = node("button", text, cls);
  b.type = "button";
  b.onclick = () => act(op, extra);
  return b;
}
function renderWorkspace(work, idle) {
  if (changed("data", [work.revision, state.point, idle, work.functions])) {
    const rows = work.recent_records.map(item => {
      const b = button(item.values.map((v, i) => `${work.columns[i].name}: ${v === "" ? "(empty)" : v}`).join(" · "),
        "point", {handle:state.point === item.id ? null : item.id}, "record");
      b.disabled = !idle;
      b.setAttribute("aria-pressed", String(state.point === item.id));
      return b;
    });
    const cells = work.memory.map(({value}) => node("p", `Memory: ${value}`));
    const info = work.count ? `${work.count} record${work.count === 1 ? "" : "s"}${work.count > 6 ? " · latest six" : ""}` :
      work.columns.length || work.memory.length || work.functions.length || work.standing.length || work.title
        ? "No records yet." : "Nothing saved yet.";
    find("saved").replaceChildren(node("p", info), ...rows, ...cells);
    const functions = work.functions.map(fn => {
      const box = node("div", "", "result");
      const pick = button(fn.name || "Calculation", "point",
        {handle:state.point === fn.id ? null : fn.id}, "record");
      pick.disabled = !idle;
      pick.setAttribute("aria-pressed", String(state.point === fn.id));
      const line = node("div", "", "line");
      const run = button("Run", "invoke", {handle:fn.id});
      run.disabled = !idle;
      line.append(node("strong", fn.result ?? "No result yet"), run);
      box.append(pick, line, node("small", ["On request", "On new records", "On a timer"][fn.event]));
      return box;
    });
    find("results").replaceChildren(...(functions.length ? functions : [node("p", "No saved calculations.")]));
    const watches = work.standing.map(x => node("p", x.text));
    find("ongoing").replaceChildren(...(watches.length ? watches : [node("p", "No ongoing requests.")]));
  }
  const form = find("insert");
  if (changed("fields", work.columns)) {
    form.hidden = !work.columns.length;
    form.replaceChildren();
    for (const column of work.columns) {
      const label = node("label", column.name);
      const field = document.createElement("input");
      field.type = column.type;
      field.required = true;
      field.maxLength = 16;
      label.append(field);
      form.append(label);
    }
    form.append(node("button", "Add record"));
  }
  for (const field of form.elements) field.disabled = !idle;
}
function render() {
  const s = state;
  const idle = s.status === "idle";
  const busy = ["thinking", "reacting", "connecting"].includes(s.status);
  const preview = s.status === "preview";
  find("name").textContent = s.workspaceName;
  find("link").hidden = !s.configured;
  find("link").textContent = s.connected ? "Disconnect" : "Connect";
  find("link").disabled = !s.connected && !idle;
  find("close").disabled = false;
  find("start").hidden = !!s.messages.length;
  find("welcome").textContent = s.connected ? "Ask a question, save a detail, or set a task to run later." :
    s.configured ? "Connect to continue the conversation. Your saved calculations can run offline." :
    "Offline. Saved calculations still run. Start with a connected intelligence service to chat.";
  if (changed("messages", s.messages)) {
    find("messages").replaceChildren(...s.messages.map(m => {
      const line = node("div", "", "message "+m.role);
      if (m.role !== "user") line.append(node("strong", m.role === "discussion" ? "Conversation" : "Reflex"));
      line.append(document.createTextNode(m.text));
      return line;
    }));
    find("thread").scrollTop = find("thread").scrollHeight;
  }
  find("draft").hidden = !preview;
  find("save").textContent = s.temporary ? "Approve job action" : "Save changes";
  find("proposal").textContent = s.pending.join("\n");
  find("save").disabled = find("discard").disabled = !preview;
  find("undo").disabled = !idle || !s.canUndo;
  find("activity").textContent = ({thinking:"Considering your request…", reacting:"Responding to a change…",
    connecting:"Connecting…", preview:s.temporary ? "Temporary work ends on shutdown." : "Nothing has been saved yet."})[s.status] || "";
  find("stop").hidden = !busy;
  find("stop").disabled = !busy;
  find("send").hidden = busy;
  input.disabled = !s.connected || preview || s.status === "uncertain";
  input.placeholder = s.connected ? "Ask a question or describe what you need" : "Conversation is offline";
  find("send").disabled = input.disabled || !input.value.trim();
  find("mic").hidden = !s.voice;
  find("mic").disabled = input.disabled;
  find("context").textContent = s.point ? "Selection attached" : "";
  renderWorkspace(s.workspace, idle);
}
let recorder;
async function dictate() {
  if (recorder) { recorder.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({audio:true});
    const chunks = [];
    recorder = new MediaRecorder(stream);
    const current = recorder;
    current.ondataavailable = e => chunks.push(e.data);
    current.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      recorder = null;
      find("mic").textContent = "Dictate";
      const context = new AudioContext({sampleRate:16000});
      try {
        const audio = await context.decodeAudioData(await new Blob(chunks).arrayBuffer());
        const samples = audio.getChannelData(0);
        const bytes = new ArrayBuffer(44+samples.length*2);
        const v = new DataView(bytes);
        const text = (offset, str) => [...str].forEach((ch, i) => v.setUint8(offset+i, ch.charCodeAt(0)));
        text(0,"RIFF"); text(8,"WAVEfmt "); text(36,"data");
        for (const [pos, val] of [[4,bytes.byteLength-8],[16,16],[24,16000],[28,32000],[40,bytes.byteLength-44]])
          v.setUint32(pos,val,true);
        for (const [pos, val] of [[20,1],[22,1],[32,2],[34,16]]) v.setUint16(pos,val,true);
        samples.forEach((s,i) => v.setInt16(44+2*i, Math.max(-1,Math.min(1,s))*32767,true));
        const result = await fetch("/voice", {method:"POST", body:bytes});
        if (!result.ok) throw new Error();
        input.value = (input.value+" "+(await result.json()).text).trim();
        input.focus();
        render();
      } catch { fault = "I couldn’t transcribe that. Please try again or type your message."; }
      finally { await context.close(); }
    };
    current.start();
    find("mic").textContent = "End dictation";
    setTimeout(() => { if (recorder === current && current.state === "recording") current.stop(); }, 26000);
  } catch { fault = "The microphone is unavailable. You can still type."; }
}
if (inspector) {
  find("capacity").onchange = e => act("capacity", {value:Number(e.target.value)});
  find("user").onchange = e => act("activity", {value:e.target.value});
} else {
  find("link").onclick = () => act(state.connected ? "disconnect" : "connect");
  find("close").onclick = () => act("shutdown");
  find("stop").onclick = find("discard").onclick = () => act("interrupt");
  find("undo").onclick = () => act("undo");
  find("save").onclick = () => act("commit", {base:state.ticket.base, id:state.ticket.identity});
  find("mic").onclick = dictate;
  input.oninput = () => { find("send").disabled = !input.value.trim() || input.disabled; };
  input.onkeydown = e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!find("send").disabled && !find("send").hidden) find("composer").requestSubmit();
    }
  };
  const identity = () => (crypto.getRandomValues(new Uint32Array(1))[0] % 2147483647)+1;
  let ticket;
  find("composer").onsubmit = async e => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text || input.disabled) return;
    if (!ticket || ticket.text !== text) {
      ticket = {id: identity(),
        base:state.workspace.revision, text};
    }
    if (await act("message", ticket)) {
      if (input.value.trim() === text) input.value = "";
      ticket = null;
      input.oninput();
    }
  };
  let appendTicket;
  find("insert").onsubmit = async e => {
    e.preventDefault();
    const fields = [...find("insert").querySelectorAll("input")];
    const values = fields.map(i => i.value);
    if (!appendTicket || JSON.stringify(appendTicket.values) !== JSON.stringify(values)) {
      appendTicket = {id:identity(), base:state.workspace.revision, values};
    }
    const request = appendTicket;
    if (await act("append", request) && appendTicket === request) {
      fields.forEach((field, i) => { if (field.value === values[i]) field.value = ""; });
      appendTicket = null;
    }
  };
}
update();
