"""Verification tests for the Voice-Controlled Snake Web UI and JS DI."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from speech_kws.features.mel import extract_log_mel
from speech_kws.models.frontends import SincNetFrontend

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = REPO_ROOT / "docs" / "index.html"

VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)


class DomSerializer(HTMLParser):
    """Parse HTML into a validated tag tree and extract script blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nodes: list[dict[str, Any]] = []
        self.stack: list[int] = []
        self.scripts: list[str] = []
        self._in_script = False
        self._script_buf: list[str] = []
        self.errors: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag_l = tag.lower()
        attr_map = {k: (v if v is not None else "") for k, v in attrs}
        classes = [c for c in attr_map.get("class", "").split() if c]
        parent_idx = self.stack[-1] if self.stack else -1
        node_idx = len(self.nodes)
        node: dict[str, Any] = {
            "idx": node_idx,
            "tag": tag_l,
            "id": attr_map.get("id", ""),
            "classes": classes,
            "attrs": attr_map,
            "text": "",
            "parent": parent_idx,
            "children": [],
        }
        self.nodes.append(node)
        if parent_idx >= 0:
            self.nodes[parent_idx]["children"].append(node_idx)
        if tag_l == "script":
            self._in_script = True
            self._script_buf = []
        if tag_l not in VOID_TAGS:
            self.stack.append(node_idx)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "script":
            self._in_script = False
            src = "".join(self._script_buf)
            if src.strip():
                self.scripts.append(src)
            self._script_buf = []
        if tag_l in VOID_TAGS:
            return
        if not self.stack:
            self.errors.append(f"Unexpected closing tag </{tag_l}>")
            return
        top_idx = self.stack[-1]
        if self.nodes[top_idx]["tag"] != tag_l:
            open_tag = self.nodes[top_idx]["tag"]
            self.errors.append(
                f"Mismatched closing </{tag_l}> for <{open_tag}>"
            )
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)
        elif self.stack:
            self.nodes[self.stack[-1]]["text"] += data


def parse_index_dom() -> DomSerializer:
    """Parse ``docs/index.html`` and assert valid balanced markup."""
    html_text = INDEX_HTML.read_text(encoding="utf-8")
    parser = DomSerializer()
    parser.feed(html_text)
    parser.close()
    assert not parser.errors, f"HTML parse errors: {parser.errors}"
    assert not parser.stack, "Unclosed HTML tags remain"
    return parser


def _build_node_harness(
    dom: DomSerializer,
    test_js: str,
    *,
    secure_context: bool = True,
    mic_mode: str = "denied",
) -> str:
    """Create a Node ``vm`` test script booting ``docs/index.html`` JS."""
    nodes_json = json.dumps(dom.nodes)
    inline_js = "\n".join(dom.scripts)
    cfg_json = json.dumps(
        {
            "secureContext": secure_context,
            "micMode": mic_mode,
        }
    )
    return f"""
const vm = require('vm');
const CFG = {cfg_json};
const RAW_NODES = {nodes_json};

const consoleErrors = [];
const uncaughtErrors = [];
let fakeNowMs = 1000;
let nextTimerId = 1;
const timers = new Map();

function fakeSetTimeout(fn, delay) {{
  const id = nextTimerId++;
  timers.set(id, {{
    id, fn, at: fakeNowMs + Math.max(0, Number(delay) || 0),
    interval: null
  }});
  return id;
}}
function fakeSetInterval(fn, delay) {{
  const id = nextTimerId++;
  const period = Math.max(1, Number(delay) || 1);
  timers.set(id, {{ id, fn, at: fakeNowMs + period, interval: period }});
  return id;
}}
function fakeClearTimer(id) {{ timers.delete(id); }}

function advanceTime(ms) {{
  const target = fakeNowMs + Math.max(0, Number(ms) || 0);
  for (let guard = 0; guard < 5000; guard++) {{
    let earliest = null;
    for (const t of timers.values()) {{
      if (t.at <= target && (!earliest || t.at < earliest.at)) {{
        earliest = t;
      }}
    }}
    if (!earliest) break;
    fakeNowMs = earliest.at;
    if (earliest.interval !== null) {{
      earliest.at = fakeNowMs + earliest.interval;
    }} else {{
      timers.delete(earliest.id);
    }}
    earliest.fn();
  }}
  fakeNowMs = target;
}}

function makeCanvasCtx() {{
  return {{
    fillStyle: '#000', strokeStyle: '#000', lineWidth: 1, globalAlpha: 1,
    font: '12px sans-serif', textAlign: 'left',
    setTransform() {{}}, clearRect() {{}}, fillRect() {{}}, strokeRect() {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}},
    arc() {{}}, rect() {{}}, clip() {{}}, save() {{}}, restore() {{}},
    stroke() {{}}, fill() {{}}, fillText() {{}}, setLineDash() {{}},
    measureText(s) {{ return {{ width: String(s || '').length * 7 }}; }}
  }};
}}

function makeClassList(el) {{
  return {{
    add(...cls) {{ cls.forEach((c) => el._classes.add(c)); }},
    remove(...cls) {{ cls.forEach((c) => el._classes.delete(c)); }},
    contains(c) {{ return el._classes.has(c); }},
    toggle(c, force) {{
      if (force === undefined) {{
        if (el._classes.has(c)) {{ el._classes.delete(c); return false; }}
        el._classes.add(c); return true;
      }}
      if (force) el._classes.add(c); else el._classes.delete(c);
      return Boolean(force);
    }}
  }};
}}

function wrapElement(desc) {{
  const el = {{
    tagName: desc.tag.toUpperCase(),
    id: desc.id || '',
    _classes: new Set(desc.classes || []),
    _attrs: Object.assign({{}}, desc.attrs || {{}}),
    dataset: {{}},
    style: {{}},
    children: [],
    parentElement: null,
    textContent: desc.text || '',
    _innerHTML: '',
    value: desc.attrs && desc.attrs.value !== undefined ? desc.attrs.value : '',
    checked: desc.attrs && Object.prototype.hasOwnProperty.call(
      desc.attrs, 'checked'
    ),
    files: [],
    clientWidth: 640,
    width: 640,
    height: Number((desc.attrs && desc.attrs['data-height']) || 240),
    isContentEditable: false,
    _listeners: new Map(),
    get offsetParent() {{
      let cur = this;
      while (cur) {{
        if (cur._classes && cur._classes.has('hidden')) return null;
        cur = cur.parentElement;
      }}
      return {{}};
    }},
    get className() {{ return Array.from(this._classes).join(' '); }},
    set className(v) {{
      this._classes = new Set(String(v || '').split(/\\s+/).filter(Boolean));
    }},
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{
      this._innerHTML = String(v || '');
      this.children = [];
      const tagRe = /<(input|option|button|div|span)\\b([^>]*)>/gi;
      let m;
      while ((m = tagRe.exec(this._innerHTML)) !== null) {{
        const cTag = m[1].toLowerCase();
        const attrStr = m[2] || '';
        const attrs = {{}};
        const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
        let am;
        while ((am = attrRe.exec(attrStr)) !== null) {{
          attrs[am[1]] = am[2] !== undefined ? am[2] : '';
        }}
        const child = wrapElement({{
          tag: cTag,
          id: attrs.id || '',
          classes: (attrs.class || '').split(/\\s+/).filter(Boolean),
          attrs,
          text: '',
          children: []
        }});
        child.parentElement = this;
        this.children.push(child);
      }}
    }},
    get options() {{
      if (this.tagName !== 'SELECT') return [];
      return this.children.filter((c) => c.tagName === 'OPTION');
    }},
    getAttribute(k) {{
      return Object.prototype.hasOwnProperty.call(this._attrs, k)
        ? this._attrs[k] : null;
    }},
    setAttribute(k, v) {{
      this._attrs[k] = String(v);
      if (k === 'id') this.id = String(v);
      if (k.startsWith('data-')) {{
        const dk = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        this.dataset[dk] = String(v);
      }}
    }},
    appendChild(child) {{
      child.parentElement = this;
      this.children.push(child);
      if (this.tagName === 'SELECT' && child.tagName === 'OPTION' &&
          !this.value) {{
        this.value = child.value;
      }}
      return child;
    }},
    addEventListener(type, fn) {{
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }},
    dispatchEvent(evt) {{
      const list = this._listeners.get(evt.type) || [];
      for (const fn of list) fn(evt);
      return true;
    }},
    click() {{ this.dispatchEvent({{ type: 'click', target: this }}); }},
    focus() {{ document.activeElement = this; }},
    querySelector(sel) {{
      const tag = sel.toUpperCase();
      for (const c of this.children) {{
        if (c.tagName === tag) return c;
        const hit = c.querySelector(sel);
        if (hit) return hit;
      }}
      return null;
    }},
    getContext() {{ return makeCanvasCtx(); }}
  }};
  el.classList = makeClassList(el);
  for (const [k, v] of Object.entries(el._attrs)) {{
    if (k.startsWith('data-')) {{
      const dk = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      el.dataset[dk] = v;
    }}
  }}
  return el;
}}

const elements = RAW_NODES.map(wrapElement);
for (const desc of RAW_NODES) {{
  const el = elements[desc.idx];
  if (desc.parent >= 0) el.parentElement = elements[desc.parent];
  el.children = desc.children.map((ci) => elements[ci]);
  if (el.tagName === 'SELECT') {{
    const opts = el.options;
    if (opts.length) el.value = opts[0].value || opts[0].textContent;
  }}
}}

function findMatches(sel) {{
  if (sel.startsWith('#')) {{
    const id = sel.slice(1);
    return elements.filter((e) => e.id === id);
  }}
  if (sel.startsWith('.')) {{
    const cls = sel.slice(1);
    return elements.filter((e) => e._classes.has(cls));
  }}
  return [];
}}

const docListeners = new Map();
const winListeners = new Map();

const document = {{
  documentElement: wrapElement({{
    tag: 'html', id: '', classes: [], attrs: {{}}, text: '', children: []
  }}),
  activeElement: null,
  getElementById(id) {{
    return elements.find((e) => e.id === id) || null;
  }},
  querySelectorAll(sel) {{ return findMatches(sel); }},
  querySelector(sel) {{ return findMatches(sel)[0] || null; }},
  createElement(tag) {{
    return wrapElement({{
      tag: tag.toLowerCase(), id: '', classes: [], attrs: {{}},
      text: '', children: []
    }});
  }},
  addEventListener(type, fn) {{
    if (!docListeners.has(type)) docListeners.set(type, []);
    docListeners.get(type).push(fn);
  }}
}};

const micTelemetry = {{
  analyserCalls: 0,
  scriptProcessorCalls: 0,
  tracksStopped: 0,
  injectSignal: false
}};

class FakeAudioContext {{
  constructor() {{
    this.sampleRate = 16000;
    this.state = 'running';
    this.destination = {{}};
  }}
  resume() {{ return Promise.resolve(); }}
  createBuffer(ch, len, sr) {{
    const data = new Float32Array(len);
    return {{ getChannelData: () => data, length: len, sampleRate: sr }};
  }}
  createBufferSource() {{
    return {{ buffer: null, connect() {{}}, start() {{}} }};
  }}
  createMediaStreamSource() {{
    return {{ connect() {{}}, disconnect() {{}} }};
  }}
  createAnalyser() {{
    return {{
      fftSize: 2048,
      getFloatTimeDomainData(buf) {{
        micTelemetry.analyserCalls++;
        if (micTelemetry.injectSignal) {{
          for (let i = 0; i < buf.length; i++) {{
            buf[i] = 0.25 * Math.sin(2 * Math.PI * 440 * i / 16000);
          }}
        }} else {{
          buf.fill(0);
        }}
      }}
    }};
  }}
  createScriptProcessor() {{
    micTelemetry.scriptProcessorCalls++;
    return {{ connect() {{}}, disconnect() {{}} }};
  }}
  decodeAudioData() {{
    return Promise.reject(new Error('force WAV parser'));
  }}
}}

let navObj = {{ clipboard: null }};
if (CFG.micMode === 'missing') {{
  navObj = {{ clipboard: null }};
}} else {{
  navObj = {{
    clipboard: null,
    mediaDevices: {{
      getUserMedia() {{
        if (CFG.micMode === 'denied') {{
          const e = new Error('Permission denied');
          e.name = 'NotAllowedError';
          return Promise.reject(e);
        }}
        if (CFG.micMode === 'not_found') {{
          const e = new Error('No device');
          e.name = 'NotFoundError';
          return Promise.reject(e);
        }}
        return Promise.resolve({{
          getTracks() {{
            return [{{ stop() {{ micTelemetry.tracksStopped++; }} }}];
          }}
        }});
      }}
    }}
  }};
}}

const storageMap = new Map();
const sandbox = {{
  console: {{
    log() {{}},
    warn() {{}},
    error(...args) {{ consoleErrors.push(args.map(String).join(' ')); }}
  }},
  Date: class extends Date {{
    static now() {{ return fakeNowMs; }}
  }},
  performance: {{ now: () => fakeNowMs }},
  setTimeout: fakeSetTimeout,
  clearTimeout: fakeClearTimer,
  setInterval: fakeSetInterval,
  clearInterval: fakeClearTimer,
  requestAnimationFrame: (cb) => fakeSetTimeout(cb, 0),
  getComputedStyle: () => ({{ getPropertyValue: () => '' }}),
  URLSearchParams,
  Event: class {{ constructor(t) {{ this.type = t; }} }},
  localStorage: {{
    getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
    setItem: (k, v) => storageMap.set(k, String(v)),
    removeItem: (k) => storageMap.delete(k)
  }},
  navigator: navObj,
  document,
  AudioContext: FakeAudioContext,
  Math, JSON, Array, Object, Number, String, Boolean, Set, Map,
  Float32Array, Float64Array, Int32Array, Uint32Array, Uint8Array,
  DataView, ArrayBuffer, Promise, Error, RegExp
}};

sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.self = sandbox;
sandbox.isSecureContext = CFG.secureContext;
sandbox.location = {{ hash: '' }};
sandbox.history = {{
  replaceState(_s, _t, u) {{ sandbox.location.hash = u; }}
}};
sandbox.matchMedia = () => ({{ matches: false }});
sandbox.addEventListener = (type, fn) => {{
  if (!winListeners.has(type)) winListeners.set(type, []);
  winListeners.get(type).push(fn);
}};
sandbox.dispatchEvent = (evt) => {{
  const list = winListeners.get(evt.type) || [];
  for (const fn of list) fn(evt);
}};
sandbox.dispatchKey = (opts) => {{
  let prevented = false;
  const evt = Object.assign(
    {{
      key: '', code: '', ctrlKey: false, metaKey: false, altKey: false,
      preventDefault() {{ prevented = true; }}
    }},
    opts
  );
  sandbox.dispatchEvent(Object.assign({{ type: 'keydown' }}, evt));
  return prevented;
}};
sandbox.advanceTime = advanceTime;
sandbox.micTelemetry = micTelemetry;

const ctx = vm.createContext(sandbox);
try {{
  vm.runInContext({json.dumps(inline_js)}, ctx, {{ filename: 'inline.js' }});
}} catch (err) {{
  uncaughtErrors.push(String(err && err.stack ? err.stack : err));
}}

async function runTests() {{
  try {{
    const runner = vm.runInContext(
      {json.dumps(f"(async function () {{\n{test_js}\n}})")},
      ctx,
      {{ filename: 'test_body.js' }}
    );
    const out = await runner();
    process.stdout.write(JSON.stringify({{
      ok: true,
      consoleErrors,
      uncaughtErrors,
      out
    }}));
  }} catch (err) {{
    uncaughtErrors.push(String(err && err.stack ? err.stack : err));
    process.stdout.write(JSON.stringify({{
      ok: false,
      consoleErrors,
      uncaughtErrors,
      out: null
    }}));
  }}
}}
runTests();
"""


def run_node_vm(
    dom: DomSerializer,
    test_js: str,
    *,
    secure_context: bool = True,
    mic_mode: str = "denied",
) -> dict[str, Any]:
    """Execute ``test_js`` against ``docs/index.html`` inside Node ``vm``."""
    harness = _build_node_harness(
        dom,
        test_js,
        secure_context=secure_context,
        mic_mode=mic_mode,
    )
    proc = subprocess.run(
        ["node", "-"],
        input=harness,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"Node exited {proc.returncode}: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["ok"], f"JS test failed: {payload['uncaughtErrors']}"
    assert payload["consoleErrors"] == [], payload["consoleErrors"]
    assert payload["uncaughtErrors"] == [], payload["uncaughtErrors"]
    return payload["out"]


@pytest.fixture(scope="module")
def parsed_dom() -> DomSerializer:
    """Return parsed DOM and script blocks for ``docs/index.html``."""
    return parse_index_dom()


def test_html_validity_and_required_snake_dom_ids(
    parsed_dom: DomSerializer,
) -> None:
    """Verify balanced HTML markup and presence of all Snake/DI DOM IDs."""
    ids = {n["id"] for n in parsed_dom.nodes if n["id"]}
    required_ids = {
        "panel-demo",
        "canvas-snake",
        "snake-score",
        "snake-status",
        "snake-cmd-log",
        "snake-model",
        "snake-frontend",
        "snake-di-badge",
        "snake-toggle",
        "snake-reset",
        "snake-pred-readout",
        "snake-gate-readout",
        "canvas-snake-heatmap",
        "snake-heatmap-label",
        "snake-probs-bars",
        "tab-snake-sim",
        "tab-snake-replay",
        "tab-snake-mic",
        "snake-mode-sim",
        "snake-mode-replay",
        "snake-mode-mic",
        "snake-clip-select",
        "snake-wav-file",
        "snake-wav-status",
        "snake-snr-slider",
        "snake-snr-val",
        "snake-snr-clean",
        "snake-noise-type",
        "snake-replay-play",
        "snake-replay-audio",
        "snake-mic-toggle",
        "snake-mic-status",
        "snake-mic-rms-val",
        "snake-mic-rms-bar",
        "snake-conf-slider",
        "snake-vad-slider",
        "snake-debounce-slider",
        "canvas-demo-mel",
        "canvas-demo-sinc",
    }
    missing = required_ids - ids
    assert not missing, f"Missing required DOM IDs: {sorted(missing)}"

    cmd_dirs = {
        n["attrs"].get("data-dir")
        for n in parsed_dom.nodes
        if "snake-cmd" in n["classes"]
    }
    assert cmd_dirs == {"up", "down", "left", "right", "stop", "go"}


def test_inline_js_compiles_and_boots_cleanly(
    parsed_dom: DomSerializer,
) -> None:
    """Compile inline JS via ``vm.Script`` and verify clean boot & API."""
    for idx, src in enumerate(parsed_dom.scripts):
        check_js = (
            "const vm=require('vm'), fs=require('fs');"
            "const s=fs.readFileSync(0,'utf8');"
            f"new vm.Script(s, {{filename:'inline_{idx}.js'}});"
        )
        proc = subprocess.run(
            ["node", "-e", check_js],
            input=src,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    out = run_node_vm(
        parsed_dom,
        """
        const api = window.SpeechSnakeDI;
        const st = api.getState();
        return {
          hasApi: Boolean(api),
          methods: [
            'registerFrontend', 'registerModel', 'setFrontend', 'setModel',
            'setGateConfig', 'getState', 'dispatchInput', 'getGameState',
            'resetGame', 'stepGame', 'synthesizeClip', 'mixAtSnr',
            'decodeWavBuffer', 'requestMic'
          ].every((m) => typeof api[m] === 'function'),
          frontends: st.frontends,
          models: st.models
        };
        """,
    )
    assert out["hasApi"] and out["methods"]
    assert {"log_mel", "sincnet", "mock"}.issubset(set(out["frontends"]))
    assert {
        "mel_conformer",
        "sincnet_conformer",
        "whisper_tiny",
        "gmm_hmm",
        "dsp_template",
        "deterministic",
    }.issubset(set(out["models"]))


def test_snake_rules_parity(parsed_dom: DomSerializer) -> None:
    """Verify grid, 6 commands, 180-deg guard, vacated-tail, and crash rules."""
    out = run_node_vm(
        parsed_dom,
        """
        const di = window.SpeechSnakeDI;
        di.setModel('deterministic');
        di.setGateConfig({ cooldownMs: 0 });
        const init = di.resetGame();

        // Ensure food is not blocking our first right-step
        // Step 1: test direct 180-deg guard ("left" while moving right)
        di.dispatchInput({ command: 'left' });
        const afterLeft = di.getGameState();

        // Rapid double turn in single tick: "up" then "left" -> must keep "up"
        // because 180-deg guard compares against committed snakeDir {1,0}
        di.dispatchInput({ command: 'up' });
        di.dispatchInput({ command: 'left' });
        const beforeTick = di.getGameState();
        di.stepGame();
        const afterUpTick = di.getGameState();

        // Test stop pauses and prevents stepGame movement
        di.dispatchInput({ command: 'stop' });
        const pausedState = di.getGameState();
        const movedWhenPaused = di.stepGame();

        // Test go resumes
        di.dispatchInput({ command: 'go' });
        const resumedState = di.getGameState();

        // Walk to top wall (y < 0) to trigger wall crash
        for (let i = 0; i < 15; i++) di.stepGame();
        const wallCrash = di.getGameState();

        // Directional command during gameOver must NOT clear gameOver or turn
        const dirBefore = Object.assign({}, wallCrash.nextDir);
        di.dispatchInput({ command: 'right' });
        const afterCrashDir = di.getGameState();

        // "go" restarts after crash
        di.dispatchInput({ command: 'go' });
        const restarted = di.getGameState();

        // Vacated-tail rule: grow to length 4, straighten, then step onto tail
        for (let attempt = 0; attempt < 5; attempt++) {
          di.resetGame();
          di.dispatchInput({ command: 'go' });
          for (let step = 0; step < 60; step++) {
            const st = di.getGameState();
            if (st.gameOver || st.body.length >= 4) break;
            const h = st.body[0];
            const f = st.food;
            let cmd = null;
            if (f.y < h.y && st.dir.y !== 1) cmd = 'up';
            else if (f.y > h.y && st.dir.y !== -1) cmd = 'down';
            else if (f.x < h.x && st.dir.x !== 1) cmd = 'left';
            else if (f.x > h.x && st.dir.x !== -1) cmd = 'right';
            else if (st.dir.x !== 0) cmd = h.y > 2 ? 'up' : 'down';
            else cmd = h.x > 2 ? 'left' : 'right';
            di.dispatchInput({ command: cmd });
            di.stepGame();
          }
          // Move into center and go straight right for 4 ticks
          const mid = di.getGameState();
          if (!mid.gameOver && mid.body.length === 4) {
            if (mid.dir.x === -1) {
              di.dispatchInput({ command: mid.body[0].y > 3 ? 'up' : 'down' });
              di.stepGame();
            }
            di.dispatchInput({ command: 'right' });
            for (let s = 0; s < 4; s++) di.stepGame();
            const cur = di.getGameState();
            if (!cur.gameOver && cur.body.length === 4 && cur.dir.x === 1 &&
                cur.body[0].x >= 4 && cur.body[0].y <= 9) {
              break;
            }
          }
        }
        // Clockwise 2x2 turns on straight 4-cell right-moving snake:
        // turn 1 down, turn 2 left -> head is now directly below body[3]!
        di.dispatchInput({ command: 'down' });
        di.stepGame();
        di.dispatchInput({ command: 'left' });
        di.stepGame();
        const preTail = di.getGameState();
        di.dispatchInput({ command: 'up' });
        di.stepGame();
        const postTail = di.getGameState();

        return {
          init,
          afterLeft,
          beforeTick,
          afterUpTick,
          pausedState,
          movedWhenPaused,
          resumedState,
          wallCrash,
          dirBefore,
          afterCrashDir,
          restarted,
          preTail,
          postTail
        };
        """,
    )
    assert out["init"]["cols"] == 22
    assert out["init"]["rows"] == 12
    assert out["init"]["body"] == [
        {"x": 6, "y": 6},
        {"x": 5, "y": 6},
        {"x": 4, "y": 6},
    ]
    assert out["init"]["dir"] == {"x": 1, "y": 0}
    assert out["init"]["running"] is False
    assert out["init"]["status"] == "Paused"

    # 180-deg guard blocked "left", then rapid "up"+"left" kept "up"
    assert out["afterLeft"]["nextDir"] == {"x": 1, "y": 0}
    assert out["beforeTick"]["nextDir"] == {"x": 0, "y": -1}
    assert out["afterUpTick"]["body"][0] == {"x": 6, "y": 5}

    assert out["pausedState"]["running"] is False
    assert out["movedWhenPaused"] is False
    assert out["resumedState"]["running"] is True

    assert out["wallCrash"]["gameOver"] is True
    assert out["wallCrash"]["status"] == "Crashed!"
    assert out["afterCrashDir"]["gameOver"] is True
    assert out["afterCrashDir"]["nextDir"] == out["dirBefore"]

    assert out["restarted"]["gameOver"] is False
    assert out["restarted"]["running"] is True
    assert out["restarted"]["score"] == 0

    # Vacated-tail rule on non-eating 4-cell loop
    assert len(out["preTail"]["body"]) >= 4
    expected_tail = out["preTail"]["body"][-1]
    assert out["postTail"]["gameOver"] is False
    assert out["postTail"]["body"][0] == expected_tail


def test_keyboard_bindings_and_guards(parsed_dom: DomSerializer) -> None:
    """Verify WASD, Arrows, Space, R, and input/tab/modifier guards."""
    out = run_node_vm(
        parsed_dom,
        """
        const di = window.SpeechSnakeDI;
        di.setModel('deterministic');
        document.getElementById('tab-demo').click();
        di.resetGame();

        // ArrowUp auto-starts and sets nextDir {0,-1}
        const pUp = dispatchKey({ key: 'ArrowUp' });
        const afterArrowUp = di.getGameState();

        // Space toggles stop
        const pSpace1 = dispatchKey({ key: ' ', code: 'Space' });
        const afterSpaceStop = di.getGameState();

        // Space toggles go
        const pSpace2 = dispatchKey({ key: ' ', code: 'Space' });
        const afterSpaceGo = di.getGameState();

        // Modifier key ignored
        const pCtrl = dispatchKey({ key: 's', ctrlKey: true });
        const afterCtrl = di.getGameState();

        // Focused SELECT ignored
        const sel = document.getElementById('snake-model');
        sel.focus();
        const pSel = dispatchKey({ key: 'ArrowDown' });
        const afterSel = di.getGameState();

        // Focused tab ignored
        const tabBtn = document.getElementById('tab-snake-sim');
        tabBtn.focus();
        const pTab = dispatchKey({ key: 'ArrowRight' });
        const afterTab = di.getGameState();

        // Blur focus back and test R reset
        document.activeElement = null;
        const pReset = dispatchKey({ key: 'r' });
        const afterR = di.getGameState();

        // Hidden panel-demo ignores keys
        document.getElementById('tab-overview').click();
        const pHidden = dispatchKey({ key: 'w' });
        const afterHidden = di.getGameState();

        return {
          pUp, afterArrowUp, pSpace1, afterSpaceStop, pSpace2, afterSpaceGo,
          pCtrl, afterCtrl, pSel, afterSel, pTab, afterTab, pReset, afterR,
          pHidden, afterHidden
        };
        """,
    )
    assert out["pUp"] is True
    assert out["afterArrowUp"]["running"] is True
    assert out["afterArrowUp"]["nextDir"] == {"x": 0, "y": -1}

    assert out["pSpace1"] is True
    assert out["afterSpaceStop"]["running"] is False
    assert out["pSpace2"] is True
    assert out["afterSpaceGo"]["running"] is True

    assert out["pCtrl"] is False
    assert out["afterCtrl"]["nextDir"] == {"x": 0, "y": -1}

    assert out["pSel"] is False
    assert out["afterSel"]["nextDir"] == {"x": 0, "y": -1}

    assert out["pTab"] is False
    assert out["afterTab"]["nextDir"] == {"x": 0, "y": -1}

    assert out["pReset"] is True
    assert out["afterR"]["running"] is False

    assert out["pHidden"] is False
    assert out["afterHidden"]["running"] is False


def test_voice_gate_confidence_cooldown_vad_and_non_commands(
    parsed_dom: DomSerializer,
) -> None:
    """Verify P>0.65, 350ms cooldown, RMS VAD silence, and non-command gate."""
    out = run_node_vm(
        parsed_dom,
        """
        const di = window.SpeechSnakeDI;
        di.setModel('deterministic');
        di.setGateConfig({
          confidenceThreshold: 0.65,
          cooldownMs: 350,
          vadRmsThreshold: 0.012
        });
        di.resetGame();

        const eqThresh = di.dispatchInput({ command: 'up', confidence: 0.65 });
        const lowConf = di.dispatchInput({ command: 'up', confidence: 0.40 });
        const nonCmd = di.dispatchInput({ command: 'tree', confidence: 0.99 });
        const pausedAfterReject = di.getGameState().running;

        const silence = di.dispatchInput({
          samples: new Float32Array(16000),
          sampleRate: 16000
        });

        const accept1 = di.dispatchInput({ command: 'up', confidence: 0.80 });
        advanceTime(100);
        const cooldownHit = di.dispatchInput({
          command: 'right',
          confidence: 0.95
        });
        advanceTime(300); // total 400 ms > 350 ms
        const accept2 = di.dispatchInput({
          command: 'right',
          confidence: 0.95
        });
        const finalNextDir = di.getGameState().nextDir;

        return {
          eqThresh, lowConf, nonCmd, pausedAfterReject,
          silence, accept1, cooldownHit, accept2, finalNextDir
        };
        """,
    )
    assert out["eqThresh"]["reason"] == "low_confidence"
    assert out["eqThresh"]["command"] is None
    assert out["lowConf"]["reason"] == "low_confidence"
    assert out["nonCmd"]["reason"] == "non_command"
    assert out["nonCmd"]["command"] is None
    assert out["pausedAfterReject"] is False

    assert out["silence"]["reason"] == "silence"
    assert out["silence"]["rawLabel"] == "silence"
    assert out["silence"]["command"] is None

    assert out["accept1"]["reason"] == "accepted"
    assert out["accept1"]["command"] == "up"
    assert out["cooldownHit"]["reason"] == "cooldown"
    assert out["cooldownHit"]["command"] is None
    assert out["accept2"]["reason"] == "accepted"
    assert out["accept2"]["command"] == "right"
    assert out["finalNextDir"] == {"x": 1, "y": 0}


def test_builtin_frontends_and_models_drive_snake(
    parsed_dom: DomSerializer,
) -> None:
    """Verify LogMel/SincNet/Mock front-ends and dsp_template accuracy."""
    out = run_node_vm(
        parsed_dom,
        """
        const di = window.SpeechSnakeDI;
        di.setGateConfig({ cooldownMs: 0, confidenceThreshold: 0.65 });
        const words = ['up', 'down', 'left', 'right', 'stop', 'go', 'tree'];
        const results = {};

        di.setModel('dsp_template');
        for (const feId of ['log_mel', 'sincnet']) {
          di.setFrontend(feId);
          results[feId] = {};
          for (const w of words) {
            di.resetGame();
            const clip = di.synthesizeClip(w);
            const r = di.dispatchInput({ samples: clip, sampleRate: 16000 });
            advanceTime(10);
            const st = di.getGameState();
            results[feId][w] = {
              rawLabel: r.rawLabel,
              command: r.command,
              reason: r.reason,
              conf: r.confidence,
              frames: r.features ? r.features.frames : 0,
              bins: r.features ? r.features.bins : 0,
              finite: r.features
                ? Array.from(r.features.data).every(Number.isFinite)
                : false,
              summary: r.features ? r.features.summary : null,
              running: st.running
            };
          }
        }

        // Verify mock frontend and legacy model alias + whisper latency
        di.setFrontend('mock');
        const mockRes = di.dispatchInput({
          samples: di.synthesizeClip('go'),
          command: 'go'
        });
        di.setModel('whisper'); // legacy alias -> whisper_tiny (260 ms)
        const whisperAliasState = di.getState().modelId;
        di.resetGame();
        const wRes = di.dispatchInput({ command: 'up', confidence: 0.95 });
        const beforeLag = di.getGameState().running;
        advanceTime(270);
        const afterLag = di.getGameState().running;

        return {
          results,
          mockFrames: mockRes.features ? mockRes.features.frames : 0,
          mockBins: mockRes.features ? mockRes.features.bins : 0,
          whisperAliasState,
          wQueued: wRes.queuedLatencyMs,
          beforeLag,
          afterLag
        };
        """,
    )
    for fe_id in ("log_mel", "sincnet"):
        for cmd in ("up", "down", "left", "right", "stop", "go"):
            entry = out["results"][fe_id][cmd]
            assert entry["rawLabel"] == cmd
            assert entry["command"] == cmd
            assert entry["reason"] == "accepted"
            assert entry["conf"] > 0.65
            assert entry["frames"] == 101
            assert entry["bins"] == 80
            assert entry["finite"] is True
            assert entry["summary"]["rms"] > 0.05
        tree_entry = out["results"][fe_id]["tree"]
        assert tree_entry["rawLabel"] == "tree"
        assert tree_entry["command"] is None
        assert tree_entry["reason"] == "non_command"
        assert tree_entry["running"] is False

    assert out["mockFrames"] == 32
    assert out["mockBins"] == 16
    assert out["whisperAliasState"] == "whisper_tiny"
    assert out["wQueued"] == 260
    assert out["beforeLag"] is False
    assert out["afterLag"] is True


def test_custom_di_providers_drive_snake(parsed_dom: DomSerializer) -> None:
    """Register and switch >=2 custom FrontEnd+Model pairs via SpeechSnakeDI."""
    out = run_node_vm(
        parsed_dom,
        """
        const di = window.SpeechSnakeDI;
        di.setGateConfig({ cooldownMs: 0 });
        const trace = [];

        di.registerFrontend({
          id: 'custom_fe_a',
          name: 'Custom FE A',
          nBins: 4,
          extract(samples) {
            trace.push('fe_a');
            return {
              frames: 2,
              bins: 4,
              data: new Float32Array([1, 2, 3, 4, 2, 3, 4, 5]),
              summary: { rms: 0.2, zcr: 0.1, highBandRatio: 0.3 }
            };
          }
        });
        di.registerModel({
          id: 'custom_model_a',
          name: 'Custom Model A',
          defaultFrontendId: 'custom_fe_a',
          latencyMs: 0,
          predict(input, fe) {
            const feat = fe.extract(input.samples || new Float32Array(160));
            trace.push('model_a');
            return {
              command: 'up',
              rawLabel: 'up',
              confidence: 0.91,
              probs: { up: 0.91 },
              latencyMs: 0,
              misfired: false,
              reason: 'accepted',
              features: feat
            };
          }
        });

        di.registerFrontend({
          id: 'custom_fe_b',
          name: 'Custom FE B',
          nBins: 6,
          extract(samples) {
            trace.push('fe_b');
            return {
              frames: 2,
              bins: 6,
              data: new Float32Array(12),
              summary: { rms: 0.3, zcr: 0.2, highBandRatio: 0.6 }
            };
          }
        });
        di.registerModel({
          id: 'custom_model_b',
          name: 'Custom Model B',
          defaultFrontendId: 'custom_fe_b',
          latencyMs: 0,
          predict(input, fe) {
            const feat = fe.extract(input.samples || new Float32Array(160));
            trace.push('model_b');
            return {
              command: 'right',
              rawLabel: 'right',
              confidence: 0.93,
              probs: { right: 0.93 },
              latencyMs: 0,
              misfired: false,
              reason: 'accepted',
              features: feat
            };
          }
        });

        di.resetGame();
        di.setModel('custom_model_a', true);
        di.dispatchInput({ samples: new Float32Array(160) });
        const afterA = di.getGameState();
        di.stepGame();
        const afterStepA = di.getGameState();

        di.setModel('custom_model_b', true);
        di.dispatchInput({ samples: new Float32Array(160) });
        const afterB = di.getGameState();
        di.stepGame();
        const afterStepB = di.getGameState();

        const feOpts = document.getElementById('snake-frontend').options.map(
          (o) => o.value
        );
        const mOpts = document.getElementById('snake-model').options.map(
          (o) => o.value
        );

        return {
          trace, afterA, afterStepA, afterB, afterStepB, feOpts, mOpts
        };
        """,
    )
    assert out["trace"] == ["fe_a", "model_a", "fe_b", "model_b"]
    assert out["afterA"]["nextDir"] == {"x": 0, "y": -1}
    assert out["afterStepA"]["body"][0] == {"x": 6, "y": 5}
    assert out["afterB"]["nextDir"] == {"x": 1, "y": 0}
    assert out["afterStepB"]["body"][0] == {"x": 7, "y": 5}
    assert {"custom_fe_a", "custom_fe_b"}.issubset(set(out["feOpts"]))
    assert {"custom_model_a", "custom_model_b"}.issubset(set(out["mOpts"]))


def test_three_input_modes_and_mic_fallbacks(
    parsed_dom: DomSerializer,
) -> None:
    """Verify Simulated, Clip Replay + WAV + SNR, and Live Mic fallbacks."""
    # Mode 1 + Mode 2 + active Mic polling (no ScriptProcessorNode!)
    out_ok = run_node_vm(
        parsed_dom,
        """
        const di = window.SpeechSnakeDI;
        di.setModel('dsp_template');
        di.setGateConfig({ cooldownMs: 0 });
        di.resetGame();

        // Mode 1: Simulated UI button click
        document.querySelectorAll('.snake-cmd')
          .find((b) => b.dataset.dir === 'up').click();
        advanceTime(10);
        const afterSimClick = di.getGameState();

        // Mode 2: Clip Replay + SNR mixer
        const clean = di.synthesizeClip('left');
        const noisy10 = di.mixAtSnr(clean, 10, 'white');
        const replayRes = di.dispatchInput({
          samples: noisy10, sampleRate: 16000, snrDb: 10, source: 'clip'
        });

        // Mode 2: Pure-JS RIFF/WAV PCM16 decode check
        const pcmCount = 1600;
        const buf = new ArrayBuffer(44 + pcmCount * 2);
        const dv = new DataView(buf);
        const writeStr = (off, s) => {
          for (let i = 0; i < s.length; i++) {
            dv.setUint8(off + i, s.charCodeAt(i));
          }
        };
        writeStr(0, 'RIFF');
        dv.setUint32(4, 36 + pcmCount * 2, true);
        writeStr(8, 'WAVE');
        writeStr(12, 'fmt ');
        dv.setUint32(16, 16, true);
        dv.setUint16(20, 1, true);
        dv.setUint16(22, 1, true);
        dv.setUint32(24, 16000, true);
        dv.setUint32(28, 32000, true);
        dv.setUint16(32, 2, true);
        dv.setUint16(34, 16, true);
        writeStr(36, 'data');
        dv.setUint32(40, pcmCount * 2, true);
        for (let i = 0; i < pcmCount; i++) {
          dv.setInt16(44 + i * 2, Math.round(8000 * Math.sin(i * 0.2)), true);
        }
        const wavDecoded = di.decodeWavBuffer(buf);

        // Mode 3: Active Mic polling via AnalyserNode (no ScriptProcessorNode)
        document.getElementById('tab-demo').click();
        micTelemetry.injectSignal = true;
        const micStart = await di.requestMic();
        advanceTime(120);
        const rmsEl = document.getElementById('snake-mic-rms-val');
        const rmsShown = rmsEl.textContent;
        // Switching away from demo tab stops mic tracks cleanly
        document.getElementById('tab-overview').click();

        return {
          afterSimClick,
          replayCmd: replayRes.command,
          wavLen: wavDecoded.samples.length,
          wavSr: wavDecoded.sampleRate,
          micStart,
          rmsShown,
          micTelemetry
        };
        """,
        mic_mode="ok",
    )
    assert out_ok["afterSimClick"]["running"] is True
    assert out_ok["afterSimClick"]["nextDir"] == {"x": 0, "y": -1}
    assert out_ok["replayCmd"] == "left"
    assert out_ok["wavLen"] == 1600
    assert out_ok["wavSr"] == 16000
    assert out_ok["micStart"]["ok"] is True
    assert float(out_ok["rmsShown"]) > 0.1
    assert out_ok["micTelemetry"]["analyserCalls"] >= 2
    assert out_ok["micTelemetry"]["scriptProcessorCalls"] == 0
    assert out_ok["micTelemetry"]["tracksStopped"] >= 1

    # Mode 3 graceful fallbacks: missing mediaDevices, NotAllowedError, insecure
    for mode, sec in (
        ("missing", True),
        ("denied", True),
        ("ok", False),
    ):
        fb = run_node_vm(
            parsed_dom,
            """
            const di = window.SpeechSnakeDI;
            const res = await di.requestMic();
            const stEl = document.getElementById('snake-mic-status');
            const status = stEl.textContent;
            di.setModel('deterministic');
            di.resetGame();
            const sim = di.dispatchInput({ command: 'right' });
            return { res, status, simCmd: sim.command };
            """,
            secure_context=sec,
            mic_mode=mode,
        )
        assert fb["res"]["ok"] is False
        assert len(fb["status"]) > 15
        assert fb["simCmd"] == "right"


def test_chrome_headless_smoke(tmp_path: Path) -> None:
    """Run headless Chrome smoke check on ``docs/index.html#tab=demo``."""
    chrome_candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    chrome_bin = next(
        (c for c in chrome_candidates if c and os.path.exists(c)),
        None,
    )
    if chrome_bin is None:
        pytest.skip("Chrome/Chromium binary not available")

    user_dir = tmp_path / "chrome_profile"
    user_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            chrome_bin,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={user_dir}",
            "--virtual-time-budget=2000",
            "--enable-logging=stderr",
            "--dump-dom",
            f"{INDEX_HTML.as_uri()}#tab=demo",
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0 and not proc.stdout.strip():
        pytest.skip(f"Headless Chrome blocked by sandbox: {proc.stderr[:200]}")

    assert proc.returncode == 0, proc.stderr
    js_err_re = re.compile(
        r"(CONSOLE.*error|Uncaught|SyntaxError|ReferenceError|TypeError)",
        re.IGNORECASE,
    )
    js_errors = [
        line for line in proc.stderr.splitlines() if js_err_re.search(line)
    ]
    assert not js_errors, f"Chrome JS console errors: {js_errors}"
    assert 'id="snake-di-badge"' in proc.stdout
    assert "FE: log_mel" in proc.stdout
    assert 'data-tid="t1"' in proc.stdout


def test_js_dsp_python_parity(parsed_dom: DomSerializer) -> None:
    """Verify JS LogMel & SincNet front-ends match Python references."""
    out = run_node_vm(
        parsed_dom,
        """
        const di = window.SpeechSnakeDI;
        const words = ['up', 'down', 'left', 'right', 'stop', 'go', 'tree'];
        const clips = {};
        for (const w of words) {
          clips[w] = Array.from(di.synthesizeClip(w));
        }
        const tone = new Float32Array(16000);
        for (let i = 0; i < 16000; i++) {
          tone[i] = 0.5 * Math.sin((2 * Math.PI * 6500 * i) / 16000);
        }
        clips.tone_6500 = Array.from(tone);

        const extracted = { log_mel: {}, sincnet: {} };
        di.registerModel({
          id: '_parity_probe',
          name: 'Parity Probe',
          latencyMs: 0,
          predict(input, fe) {
            const feat = fe.extract(input.samples, 16000);
            extracted[input.feId][input.key] = {
              frames: feat.frames,
              bins: feat.bins,
              data: Array.from(feat.data)
            };
            return {
              command: 'up',
              rawLabel: 'up',
              confidence: 0.99,
              probs: { up: 0.99 },
              latencyMs: 0,
              misfired: false,
              reason: 'accepted'
            };
          }
        });

        di.setGateConfig({ cooldownMs: 0 });
        di.setModel('_parity_probe');
        for (const feId of ['log_mel', 'sincnet']) {
          di.setFrontend(feId);
          for (const [key, arr] of Object.entries(clips)) {
            di.dispatchInput({
              samples: new Float32Array(arr),
              feId,
              key,
              bypassCooldown: true
            });
          }
        }
        return { clips, extracted };
        """,
    )

    sinc_fe = SincNetFrontend(init_mode="mel").eval()
    with torch.no_grad():
        for key, wav_list in out["clips"].items():
            wav = np.asarray(wav_list, dtype=np.float32)

            py_mel = extract_log_mel(wav, 16000)
            js_mel_obj = out["extracted"]["log_mel"][key]
            assert (js_mel_obj["frames"], js_mel_obj["bins"]) == (101, 80)
            js_mel = np.asarray(js_mel_obj["data"], dtype=np.float32).reshape(
                101, 80
            )
            mel_corr = float(np.corrcoef(py_mel.ravel(), js_mel.ravel())[0, 1])
            mel_diff = float(np.max(np.abs(py_mel - js_mel)))
            assert mel_corr > 0.99999, (key, mel_corr)
            assert mel_diff < 1e-2, (key, mel_diff)

            py_sinc = (
                sinc_fe(torch.from_numpy(wav).unsqueeze(0)).squeeze(0).numpy()
            )
            js_sinc_obj = out["extracted"]["sincnet"][key]
            assert (js_sinc_obj["frames"], js_sinc_obj["bins"]) == (101, 80)
            js_sinc = np.asarray(js_sinc_obj["data"], dtype=np.float32).reshape(
                101, 80
            )
            sinc_corr = float(
                np.corrcoef(py_sinc.ravel(), js_sinc.ravel())[0, 1]
            )
            assert sinc_corr > 0.9999, (key, sinc_corr)


def test_ui_polish_edge_cases(parsed_dom: DomSerializer) -> None:
    """Verify tab-leave pending cancel, summary Space, error gate, FE cache."""
    out = run_node_vm(
        parsed_dom,
        """
        const di = window.SpeechSnakeDI;
        di.setGateConfig({ cooldownMs: 0 });
        document.getElementById('tab-demo').click();

        // 1a. Pending whisper_tiny timeout cancelled when leaving Demo paused
        di.resetGame();
        di.setModel('whisper_tiny');
        di.dispatchInput({ command: 'up', confidence: 0.95 });
        document.getElementById('tab-overview').click();
        advanceTime(300);
        const afterLeaveWhilePaused = di.getGameState();

        // 1b. Pending whisper_tiny timeout cancelled on manual pause toggle
        document.getElementById('tab-demo').click();
        di.resetGame();
        di.dispatchInput({ command: 'go', confidence: 0.95 });
        advanceTime(300); // running = true
        di.dispatchInput({ command: 'down', confidence: 0.95 }); // queued 260ms
        document.getElementById('snake-toggle').click(); // pause manually
        advanceTime(300);
        const afterManualPause = di.getGameState();

        // 2. Space focused on <summary> is ignored (lets <details> toggle)
        di.resetGame();
        const summaryEl = document.getElementById('panel-demo')
          .querySelector('summary');
        summaryEl.focus();
        const spaceOnSummaryPrevented = dispatchKey({
          key: ' ',
          code: 'Space'
        });
        const afterSpaceOnSummary = di.getGameState();
        document.activeElement = null;

        // 3. Throwing model preserves reason === 'error'
        di.registerModel({
          id: 'throwing_model',
          name: 'Throwing Model',
          latencyMs: 0,
          predict() {
            throw new Error('boom');
          }
        });
        di.setModel('throwing_model');
        const errRes = di.dispatchInput({ command: 'up', confidence: 0.99 });

        // 4. Re-registering frontend under identical id/nBins/name clears cache
        di.setModel('dsp_template');
        const makeCustomFe = (gainIdx) => ({
          id: 're_reg_fe',
          name: 'ReReg FE',
          nBins: 80,
          extract(samples) {
            const out = new Float32Array(101 * 80).fill(-10);
            const rms = samples.reduce((a, x) => a + x * x, 0) / samples.length;
            if (rms > 1e-6) {
              for (let t = 0; t < 101; t++) {
                out[t * 80 + gainIdx] = 5.0;
              }
            }
            return {
              frames: 101,
              bins: 80,
              data: out,
              summary: { rms: Math.sqrt(rms), zcr: 0.1, highBandRatio: 0.5 }
            };
          }
        });
        di.registerFrontend(makeCustomFe(5));
        di.setFrontend('re_reg_fe');
        const firstRun = di.dispatchInput({
          samples: di.synthesizeClip('up'),
          sampleRate: 16000
        });
        // Re-register with identical id/nBins/name but distinct extraction
        let callsV2 = 0;
        const feV2 = makeCustomFe(40);
        const origExtract = feV2.extract;
        feV2.extract = (samples) => {
          callsV2++;
          return origExtract(samples);
        };
        di.registerFrontend(feV2);
        const secondRun = di.dispatchInput({
          samples: di.synthesizeClip('up'),
          sampleRate: 16000
        });

        return {
          afterLeaveWhilePaused,
          afterManualPause,
          hasSummary: Boolean(summaryEl),
          spaceOnSummaryPrevented,
          afterSpaceOnSummary,
          errRes,
          firstReason: firstRun.reason,
          secondReason: secondRun.reason,
          callsV2
        };
        """,
    )

    assert out["afterLeaveWhilePaused"]["running"] is False
    assert out["afterLeaveWhilePaused"]["nextDir"] == {"x": 1, "y": 0}
    assert out["afterManualPause"]["running"] is False
    assert out["afterManualPause"]["nextDir"] == {"x": 1, "y": 0}
    assert out["hasSummary"] is True
    assert out["spaceOnSummaryPrevented"] is False
    assert out["afterSpaceOnSummary"]["running"] is False
    assert out["errRes"]["reason"] == "error"
    assert out["errRes"]["command"] is None
    assert out["callsV2"] >= 8  # 7 template builds + 1 inference call


def test_keyboard_bypass_and_custom_model_vad_enforcement(
    parsed_dom: DomSerializer,
) -> None:
    """Verify keyboard bypasses predict() and custom models enforce VAD."""
    out = run_node_vm(
        parsed_dom,
        """
        const di = window.SpeechSnakeDI;
        di.resetGame();
        di.setGateConfig({ cooldownMs: 0, vadRmsThreshold: 0.012 });
        let modelCalls = 0;

        di.registerFrontend({
          id: 'vad_check_fe',
          name: 'VAD Check FE',
          nBins: 4,
          extract(samples) {
            let s2 = 0;
            for (let i = 0; i < samples.length; i++) {
              s2 += samples[i] * samples[i];
            }
            const rms = samples.length ? Math.sqrt(s2 / samples.length) : 0;
            return {
              frames: 2,
              bins: 4,
              data: new Float32Array(8),
              summary: { rms, zcr: 0, highBandRatio: 0 }
            };
          }
        });
        di.registerModel({
          id: 'fixed_right_model',
          name: 'Fixed Right Model',
          defaultFrontendId: 'vad_check_fe',
          latencyMs: 0,
          predict() {
            modelCalls += 1;
            return {
              command: 'right',
              rawLabel: 'right',
              confidence: 0.99,
              probs: { right: 0.99 },
              latencyMs: 0,
              misfired: false,
              reason: 'accepted'
            };
          }
        });
        di.setModel('fixed_right_model');

        // Keyboard input must bypass custom model.predict() and report Keyboard
        const kbUp = di.dispatchInput({
          command: 'up', source: 'keyboard', bypassCooldown: true
        });
        const logText = document.getElementById('snake-cmd-log').textContent;
        const callsAfterKb = modelCalls;

        // Silent audio to custom model without features must be gated by VAD
        const silRes = di.dispatchInput({
          samples: new Float32Array(1600), sampleRate: 16000
        });
        const snapAfterSil = di.getGameState();

        return { kbUp, logText, callsAfterKb, silRes, snapAfterSil };
        """,
    )
    assert out["callsAfterKb"] == 0
    assert out["kbUp"]["command"] == "up"
    assert out["kbUp"]["reason"] == "accepted"
    assert "via Keyboard" in out["logText"]
    assert out["silRes"]["reason"] == "silence"
    assert out["silRes"]["command"] is None
    assert out["snapAfterSil"]["running"] is True
    assert out["snapAfterSil"]["nextDir"] == {"x": 0, "y": -1}


def test_web_snake_tier5_edge_guards_and_mic_concurrency(
    parsed_dom: DomSerializer,
) -> None:
    """Verify paused 180 guard, crash pending clear, mic lock, and NaN DSP."""
    out = run_node_vm(
        parsed_dom,
        """
        const di = window.SpeechSnakeDI;
        di.setModel('deterministic');
        di.setGateConfig({ cooldownMs: 0, vadRmsThreshold: 0.012 });

        // 1. Paused 180-deg guard ('left' while facing right) must not start
        di.resetGame();
        const revPaused = di.dispatchInput({ command: 'left' });
        const afterRevPaused = di.getGameState();

        // 2. Crash clears pending delayed 'go' from whisper_tiny (260ms)
        di.setModel('whisper_tiny');
        di.resetGame();
        di.dispatchInput({ command: 'go', confidence: 0.95 });
        advanceTime(300); // running = true
        di.dispatchInput({ command: 'go', confidence: 0.95 }); // queued 260ms
        for (let i = 0; i < 30; i++) {
          if (di.getGameState().gameOver) break;
          di.stepGame();
        }
        const crashedSnap = di.getGameState();
        advanceTime(350);
        const afterCrashDelay = di.getGameState();

        // 3. computeWaveformStats / mixAtSnr NaN & empty-string SNR guards
        const clean = new Float32Array(1600).fill(0.25);
        const mixedEmptySnr = di.mixAtSnr(clean, '');
        const emptySnrUnmodified = mixedEmptySnr.every(
          (v, i) => v === clean[i]
        );

        const noisyIn = new Float32Array(1600).fill(0.25);
        noisyIn[0] = NaN;
        noisyIn[1] = Infinity;
        const mixedNan = di.mixAtSnr(noisyIn, 10);
        const mixedNanAllFinite = mixedNan.every((v) => Number.isFinite(v));

        // Loud waveform with one NaN sample must not be treated as silence
        di.registerFrontend({
          id: 'no_summary_fe',
          name: 'No Summary FE',
          nBins: 4,
          extract() {
            return { frames: 1, bins: 4, data: new Float32Array(4) };
          }
        });
        di.registerModel({
          id: 'no_feat_up_model',
          name: 'No Feat Up',
          defaultFrontendId: 'no_summary_fe',
          latencyMs: 0,
          predict() {
            return {
              command: 'up',
              rawLabel: 'up',
              confidence: 0.95,
              probs: { up: 0.95 },
              latencyMs: 0,
              misfired: false,
              reason: 'accepted'
            };
          }
        });
        di.setModel('no_feat_up_model');
        di.resetGame();
        const nanWavRes = di.dispatchInput({
          samples: noisyIn, sampleRate: 16000
        });

        return {
          revPaused,
          afterRevPaused,
          crashedSnap,
          afterCrashDelay,
          emptySnrUnmodified,
          mixedNanAllFinite,
          nanWavReason: nanWavRes.reason
        };
        """,
    )
    assert out["revPaused"]["reason"] == "accepted"
    assert out["afterRevPaused"]["running"] is False
    assert out["afterRevPaused"]["status"] == "Paused"
    assert out["crashedSnap"]["gameOver"] is True
    assert out["afterCrashDelay"]["gameOver"] is True
    assert out["afterCrashDelay"]["running"] is False
    assert out["emptySnrUnmodified"] is True
    assert out["mixedNanAllFinite"] is True
    assert out["nanWavReason"] == "accepted"

    # 4. Concurrent requestMic() calls must share a single getUserMedia stream
    mic_out = run_node_vm(
        parsed_dom,
        """
        let gumCalls = 0;
        const origGum = navigator.mediaDevices.getUserMedia.bind(
          navigator.mediaDevices
        );
        navigator.mediaDevices.getUserMedia = () => {
          gumCalls += 1;
          return new Promise((resolve) => {
            setTimeout(() => origGum().then(resolve), 20);
          });
        };

        const p1 = window.SpeechSnakeDI.requestMic();
        const p2 = window.SpeechSnakeDI.requestMic();
        advanceTime(30);
        const [r1, r2] = await Promise.all([p1, p2]);
        const stopRes = await window.SpeechSnakeDI.requestMic();

        // Cancel in-flight requestMic() by switching tab away mid-await
        const p3 = window.SpeechSnakeDI.requestMic();
        document.getElementById('tab-overview').click();
        advanceTime(30);
        const r3 = await p3;

        return {
          gumCalls,
          r1Ok: r1.ok && r1.active,
          r2Ok: r2.ok && r2.active,
          stopActive: stopRes.active,
          r3Cancelled: !r3.ok && r3.reason === 'cancelled',
          tracksStopped: micTelemetry.tracksStopped
        };
        """,
        mic_mode="granted",
    )
    assert mic_out["gumCalls"] == 2  # 1 for concurrent p1/p2, 1 for p3
    assert mic_out["r1Ok"] is True
    assert mic_out["r2Ok"] is True
    assert mic_out["stopActive"] is False
    assert mic_out["r3Cancelled"] is True
    assert mic_out["tracksStopped"] == 2
