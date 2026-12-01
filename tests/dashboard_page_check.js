// Runs the dashboard page's own script against a small stand-in for the browser's DOM, feeds
// it the events the server sends, and checks what it draws and what it asks the server to do.
// Used by tests/test_dashboard.py when node is installed:
//   node dashboard_page_check.js PAGE.html STATE.json
// STATE.json is a real "state" event taken from a running dashboard.
"use strict";
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

const html = fs.readFileSync(process.argv[2], "utf8");
const state = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const script = html.match(/<script>([\s\S]*)<\/script>/)[1];

const made = [];
class Node {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.className = "";
    this.dataset = {};
    this.attrs = {};
    this.listeners = {};
    this.title = "";
    this.value = "";
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.removed = false;
    this._text = "";
    made.push(this);
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  append(...nodes) { this.children.push(...nodes); }
  prepend(node) { this.children.unshift(node); }
  remove() { this.removed = true; }
  setAttribute(key, value) { this.attrs[key] = value; }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  click() { return Promise.all((this.listeners.click || []).map((fn) => fn())); }
  find(test, out = []) {
    if (test(this)) out.push(this);
    this.children.forEach((c) => c.find && c.find(test, out));
    return out;
  }
}
class Text {
  constructor(value) { this.textContent = String(value); }
}

const ids = {};
for (const id of ["pipeline", "counters", "prompt", "max", "count", "requests", "message", "conn",
    "theme", "batch", "batchnote", "log", "burst", "refused"]) {
  ids[id] = new Node("div");
}
ids.prompt.value = "The capital of France is";
ids.max.value = "16";
ids.count.value = "4";
const modeButtons = ["one", "eight", "flood", "n"].map((mode) => {
  const button = new Node("button");
  button.dataset.mode = mode;
  return button;
});

const sources = [];
class EventSource {
  constructor(url) { this.url = url; this.listeners = {}; this.readyState = 0; sources.push(this); }
  addEventListener(type, fn) { this.listeners[type] = fn; }
  close() { this.readyState = 2; this.closed = true; }
  emit(type, data) { this.listeners[type]({ data: JSON.stringify(data) }); }
}
const fetched = [];
const timers = [];
const sandbox = {
  document: {
    getElementById: (id) => ids[id],
    createElement: (tag) => new Node(tag),
    createTextNode: (text) => new Text(text),
    querySelectorAll: () => modeButtons,
  },
  EventSource,
  fetch: async (path, options) => {
    const body = JSON.parse(options.body);
    fetched.push({ path, body, headers: options.headers });
    const reply = body.mode === "n" ? { ok: true, ids: ["d60", "d61", "d62"], skipped: 1 }
      : { ok: true, ids: ["d1"], skipped: 0 };
    return { ok: true, json: async () => reply };
  },
  console,
  setTimeout: (fn, ms) => { timers.push({ fn, ms }); return timers.length; },
  clearTimeout: () => {},
};
vm.runInNewContext(script, sandbox, { filename: "dashboard page script" });

const source = sources[0];
assert.strictEqual(source.url, "/events", "the page reads /events");
const stageCards = ids.pipeline.find((x) => x.dataset.box === "stage");
assert.deepStrictEqual(stageCards.map((c) => c.dataset.stage), ["0", "1"], "one box per stage, in order");
assert.strictEqual(ids.pipeline.find((x) => x.dataset.box === "gateway").length, 1, "a gateway box");
const fact = (key) => [ids.pipeline, ids.counters].flatMap((n) => n.find((x) => x.dataset.key === key))[0];
const value = (key) => fact(key).children[0].textContent;
const counterKeys = ["running", "queued", "flight", "ram", "rate", "rejects", "stale", "dups"];
for (const key of counterKeys) assert.ok(fact(key), "a counter " + key);
assert.strictEqual(ids.counters.children.length, 4, "four counters under the pipeline");
const logText = () => ids.log.children.filter((c) => !c.removed).map((c) => c.textContent).join("\n");

// ---- the state event the server sends is drawn
source.emit("state", state);
const badge = (n) => stageCards[n].find((x) => x.className === "badge")[0];
for (const stage of ["0", "1"]) {
  assert.strictEqual(badge(Number(stage)).textContent, state.stages[stage].state);
  const text = stageCards[Number(stage)].textContent;
  assert.ok(text.includes(String(state.stages[stage].epoch)), "the epoch is shown");
  assert.ok(text.includes(state.stages[stage].addr), "the address is shown");
  assert.ok(/MiB|GiB/.test(text), "free RAM is shown in units");
  assert.ok(text.includes("worker running"), "the worker state from the supervisor is shown");
  const host = state.stages[stage].addr.replace(/:\d+$/, "");
  assert.ok(text.includes(state.hosts[stage].os + " laptop, " + host), "which laptop: " + text);
}
assert.strictEqual(value("running"), `${state.running} / ${state.max_running}`, "running");
assert.strictEqual(value("queued"), `${state.queued} / ${state.max_queued}`, "queued");
assert.strictEqual(value("dups"), "0", "duplicate tokens");
assert.strictEqual(fact("ram").children[2].textContent,
  state.hosts.gateway.os + " laptop, " + state.hosts.gateway.host, "the gateway's laptop");
assert.notStrictEqual(fact("dups").dataset.bad, "true");
assert.strictEqual(logText(), "", "the first state is not an event");

// ---- without --batch-control the size is shown and cannot be changed
const batchButtons = ids.batch.children;
assert.deepStrictEqual(batchButtons.map((b) => b.textContent), ["1", "2", "4", "8", "16"]);
assert.ok(batchButtons.every((b) => b.disabled), "disabled without --batch-control");
assert.ok(ids.batchnote.textContent.includes("--batch-control"), "and says why");
assert.strictEqual(batchButtons[0].attrs["aria-pressed"], "true", "the size in use is marked");

// ---- a request streams, a stage dies under it, and it resumes
source.emit("start", { id: "d0", prompt: "an earlier request", max_tokens: 4 });
source.emit("token", { id: "d0", rid: 7, step: 0, text: "A", duplicate: false });
source.emit("token", { id: "d0", rid: 7, step: 1, text: "B", duplicate: false });
source.emit("end", { id: "d0", outcome: "done", tokens: 2 });
const clean = ids.requests.children[0];
assert.ok(clean.textContent.includes("2 tokens, steps 0 to 1 each once"), "a clean stream says so");
source.emit("start", { id: "d1", prompt: "The capital", max_tokens: 8 });
assert.strictEqual(ids.requests.children.length, 2);
source.emit("token", { id: "d1", rid: 8, step: 0, text: "Hello", duplicate: false });
source.emit("token", { id: "d1", rid: 8, step: 1, text: " <img src=x onerror=alert(1)>", duplicate: false });
const card = ids.requests.children[0];
assert.ok(card.textContent.includes("Hello <img src=x onerror=alert(1)>"), "model text is text");
assert.ok(card.textContent.includes("rid 8"), "the gateway's request id is shown");
assert.ok(!clean.textContent.includes("Hello"), "tokens go to their own card");
assert.strictEqual(made.filter((n) => n.tag === "img").length, 0, "no element made from text");

// ---- a dead stage and a duplicate are shown as bad
const dead = JSON.parse(JSON.stringify(state));
dead.stages["1"].state = "dead";
dead.duplicates = 2;
dead.discards = { duplicate: 1, unknown_request: 3 };
dead.stale = 4;
source.emit("state", dead);
assert.strictEqual(badge(1).textContent, "dead");
assert.strictEqual(badge(1).dataset.state, "dead");
assert.strictEqual(fact("dups").dataset.bad, "true", "duplicates above 0 are flagged");
assert.ok(fact("stale").title.includes("unknown_request: 3"), "stale reasons on hover");
assert.ok(logText().includes("Stage 1 declared dead"), "the death is an event");
assert.ok(logText().includes("3 stale outputs dropped (unknown_request)"), "drops are events");
assert.ok(logText().includes("2 duplicate tokens delivered"), "duplicates are events");
assert.strictEqual(card.dataset.paused, "true", "a running request waits for the failover");
assert.strictEqual(card.find((x) => x.dataset.kind === "down").length, 1, "and is marked where it stopped");
assert.notStrictEqual(clean.dataset.paused, "true", "an ended request is not");

const back = JSON.parse(JSON.stringify(dead));
back.stages["1"].state = "alive";
back.stages["1"].epoch = state.stages["1"].epoch + 1;
source.emit("state", back);
assert.ok(logText().includes("Stage 1 registered with epoch " + back.stages["1"].epoch), "a new epoch is an event");
source.emit("token", { id: "d1", rid: 8, step: 2, text: "!", duplicate: false });
const resumed = card.find((x) => x.dataset.kind === "resume");
assert.strictEqual(resumed.length, 1, "the resume is marked");
assert.ok(resumed[0].textContent.includes("resumed at step 2"), resumed[0].textContent);
assert.ok(resumed[0].textContent.includes("next step in order"), "with the step order checked");
assert.notStrictEqual(card.dataset.paused, "true");
source.emit("token", { id: "d1", rid: 8, step: 2, text: "?", duplicate: true });
assert.strictEqual(card.find((x) => x.className === "dup").length, 1, "a duplicate is marked");
source.emit("token", { id: "d1", rid: 8, step: 5, text: ".", duplicate: false });
const gap = card.find((x) => x.dataset.kind === "gap");
assert.ok(gap.length === 1 && gap[0].textContent === "steps 3 to 4 missing", "a gap is marked");
source.emit("end", { id: "d1", outcome: "done", tokens: 5 });
assert.strictEqual(card.find((x) => x.className === "badge")[0].textContent, "done");
assert.ok(card.textContent.includes("1 duplicate, 1 gaps, through 1 failover"), card.textContent);
source.emit("start", { id: "d2", prompt: "x", max_tokens: 4 });
source.emit("end", { id: "d2", outcome: "RESOURCE_EXHAUSTED", detail: "queue full", tokens: 0 });
assert.ok(ids.requests.children[0].removed, "a request refused before a token leaves the grid");
assert.ok(ids.refused.textContent.includes("1 ended before a first token (RESOURCE_EXHAUSTED 1)"),
  ids.refused.textContent);
const chip = ids.refused.find((x) => x.tag === "span" && x.textContent === "d2")[0];
assert.strictEqual(chip.title, "RESOURCE_EXHAUSTED: queue full", "with its reason on hover");
source.emit("token", { id: "gone", step: 0, text: "x", duplicate: false }); // no card: ignored

// ---- with --batch-control the size can be set, and the page shows what is in use
const control = JSON.parse(JSON.stringify(back));
control.batch_control = true;
control.batch = { max_batch: 4, window_ms: 2 };
source.emit("state", control);
assert.ok(batchButtons.every((b) => !b.disabled), "enabled with --batch-control");
assert.strictEqual(batchButtons[2].attrs["aria-pressed"], "true", "4 is in use");
assert.ok(ids.batchnote.textContent.includes("In use: 4, window 2 ms"));
assert.ok(logText().includes("Micro-batch now 4, window 2 ms"), "a new setting is an event");

// ---- the cards are capped
const shown = () => ids.requests.children.filter((c) => !c.removed);
for (let i = 3; i < 40; i++) source.emit("start", { id: `d${i}`, prompt: "x", max_tokens: 1 });
assert.ok(shown().length >= 37, "running cards are never dropped for newer ones");
for (let i = 3; i < 40; i++) {
  source.emit("token", { id: `d${i}`, step: 0, text: "t", duplicate: false });
  source.emit("end", { id: `d${i}`, outcome: "done", tokens: 1 });
}
assert.ok(shown().length <= 24, "at most 24 cards once they end");
assert.ok(shown().some((c) => c.textContent.includes("d39")), "the newest are kept");
for (let i = 100; i < 230; i++) source.emit("start", { id: `d${i}`, prompt: "x", max_tokens: 1 });
assert.ok(shown().length <= 100, "and at most 100 in all");

// ---- a stream the server refuses is tried again later, not left dead
source.readyState = 2; // what a browser does after a 503 on /events
source.onerror();
assert.ok(ids.conn.textContent.includes("trying again"), "the page says it will try again");
assert.strictEqual(ids.conn.dataset.up, "false");
assert.ok(source.closed, "the dead stream is closed");
assert.strictEqual(timers.length, 1);
assert.strictEqual(timers[0].ms, 5000);
timers[0].fn();
assert.strictEqual(sources.length, 2, "a new stream is opened");
sources[1].onopen();
assert.strictEqual(ids.conn.textContent, "live");
sources[1].emit("state", state);
assert.strictEqual(badge(0).textContent, state.stages["0"].state, "and it is drawn from");
sources[1].readyState = 0; // a dropped stream the browser retries itself
sources[1].onerror();
assert.strictEqual(ids.conn.textContent, "disconnected, retrying");
assert.strictEqual(timers.length, 1, "no second timer while the browser retries");

// ---- the buttons ask the server for what they say
(async () => {
  await modeButtons[1].click();
  assert.deepStrictEqual(fetched.at(-1).body, {
    prompt: "The capital of France is", max_tokens: 16, mode: "eight",
  });
  assert.strictEqual(fetched.at(-1).path, "/generate");
  assert.strictEqual(fetched.at(-1).headers["Content-Type"], "application/json");
  await modeButtons[2].click();
  assert.strictEqual(fetched.at(-1).body.mode, "flood");
  const button = (stage, label) =>
    stageCards[stage].find((x) => x.tag === "button" && x.textContent === label)[0];
  await button(1, "Kill").click();
  assert.deepStrictEqual(fetched.at(-1).body, { stage: 1, action: "kill" });
  assert.strictEqual(fetched.at(-1).path, "/fault");
  await button(0, "Freeze").click();
  assert.deepStrictEqual(fetched.at(-1).body, { stage: 0, action: "suspend" });
  await button(0, "Unfreeze").click();
  assert.deepStrictEqual(fetched.at(-1).body, { stage: 0, action: "resume" });
  assert.ok(ids.message.textContent.includes("Unfreeze stage 0"), "the result is said");
  sources[1].emit("state", control);
  await batchButtons[3].click();
  assert.deepStrictEqual(fetched.at(-1).body, { max_batch: 8 });
  assert.strictEqual(fetched.at(-1).path, "/batch");
  assert.ok(ids.batchnote.textContent.includes("Asked for 8"), "a request not yet applied says so");
  sources[1].emit("state", { ...control, batch: { max_batch: 8, window_ms: 2 } });
  assert.ok(ids.batchnote.textContent.includes("In use: 8"), "and the applied size replaces it");

  // ---- Send N asks for the count typed, and its burst is summed up live
  sources[1].emit("start", { id: "d60", prompt: "x", max_tokens: 4 }); // may come before the reply
  await modeButtons[3].click();
  assert.deepStrictEqual(fetched.at(-1).body, {
    prompt: "The capital of France is", max_tokens: 16, mode: "n", count: 4,
  });
  const burst = () => ids.burst.textContent;
  assert.ok(burst().includes("Send N (4)"), burst());
  assert.ok(burst().includes("4 asked, 3 sent: 3 served, 0 refused, 1 not started"), burst());
  sources[1].emit("start", { id: "d61", prompt: "x", max_tokens: 4 });
  sources[1].emit("start", { id: "d62", prompt: "x", max_tokens: 4 });
  sources[1].emit("token", { id: "d60", rid: 1, step: 0, text: "a", duplicate: false });
  sources[1].emit("end", { id: "d61", outcome: "RESOURCE_EXHAUSTED", detail: "queue full", tokens: 0 });
  sources[1].emit("end", { id: "d62", outcome: "UNAVAILABLE", detail: "gone", tokens: 0 });
  assert.ok(burst().includes("3 sent: 1 served, 1 refused (RESOURCE_EXHAUSTED), 1 failed (UNAVAILABLE 1)"), burst());
  assert.ok(burst().includes("1streaming"), "live counts: " + burst());
  sources[1].emit("end", { id: "d60", outcome: "done", tokens: 1 });
  assert.ok(burst().includes("1done") && burst().includes("0streaming"), burst());
  console.log("page script ok");
})().catch((err) => { console.error(err); process.exit(1); });
