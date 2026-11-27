"""Unit, HTML structure, Node vm JS, and Chrome tests for build_report."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_HTML = REPO_ROOT / "docs" / "report.html"
INDEX_HTML = REPO_ROOT / "docs" / "index.html"
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_report.py"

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


def _load_build_report() -> Any:
    spec = importlib.util.spec_from_file_location("build_report", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_report"] = mod
    spec.loader.exec_module(mod)
    return mod


class _DomRecorder(HTMLParser):
    """Parse HTML into serializable nodes and inline scripts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nodes: list[dict[str, Any]] = []
        self.stack: list[int] = []
        self.errors: list[str] = []
        self.scripts: list[dict[str, Any]] = []
        self._in_script = False
        self._script_attrs: dict[str, str] = {}
        self._script_buf: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag_l = tag.lower()
        attr_map = {k: (v if v is not None else "") for k, v in attrs}
        parent_idx = self.stack[-1] if self.stack else -1
        node_idx = len(self.nodes)
        self.nodes.append(
            {
                "idx": node_idx,
                "tag": tag_l,
                "id": attr_map.get("id", ""),
                "classes": [c for c in attr_map.get("class", "").split() if c],
                "attrs": attr_map,
                "text": "",
                "parent": parent_idx,
                "children": [],
            }
        )
        if parent_idx >= 0:
            self.nodes[parent_idx]["children"].append(node_idx)
        if tag_l == "script":
            self._in_script = True
            self._script_attrs = attr_map
            self._script_buf = []
        if tag_l not in VOID_TAGS:
            self.stack.append(node_idx)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "script":
            self._in_script = False
            content = "".join(self._script_buf)
            if self.stack:
                self.nodes[self.stack[-1]]["text"] = content
            self.scripts.append(
                {
                    "id": self._script_attrs.get("id", ""),
                    "type": self._script_attrs.get("type", ""),
                    "text": content,
                }
            )
            self._script_buf = []
        if tag_l in VOID_TAGS:
            return
        if not self.stack:
            self.errors.append(f"Unexpected </{tag_l}>")
            return
        top_idx = self.stack[-1]
        if self.nodes[top_idx]["tag"] != tag_l:
            open_t = self.nodes[top_idx]["tag"]
            self.errors.append(f"Mismatched </{tag_l}> for <{open_t}>")
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)
        elif self.stack:
            self.nodes[self.stack[-1]]["text"] += data


def _parse_html_file(path: Path) -> _DomRecorder:
    rec = _DomRecorder()
    rec.feed(path.read_text(encoding="utf-8"))
    rec.close()
    assert not rec.errors, f"HTML errors in {path}: {rec.errors}"
    assert not rec.stack, f"Unclosed tags in {path}"
    return rec


def _seed_synthetic_repo(root: Path) -> None:
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "mps_benchmark.json").write_text(
        json.dumps(
            {
                "backbone_params": 364019,
                "benchmarks": {
                    "mel_conformer_fp32": {"median_step_ms": 47.5},
                    "sincnet_conformer_fp32": {"median_step_ms": 1888.0},
                    "sincnet_conformer_fp16": {
                        "median_step_ms": 530.4,
                        "est_100_epochs_min": 292.6,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    def _cond(key: str, dom: str, snr: float | None, acc: float, rate: float):
        mp = {
            p: {
                "word_a": p.split("_vs_")[0],
                "word_b": p.split("_vs_")[1],
                "a_as_b_rate": rate,
            }
            for p in (
                "tree_vs_three",
                "no_vs_go",
                "on_vs_off",
                "four_vs_five",
                "bed_vs_bird",
            )
        }
        return {
            "condition": key,
            "domain": dom,
            "snr_db": snr,
            "accuracy": acc,
            "macro_f1": acc - 0.01,
            "minimal_pairs": mp,
            "confusion_matrix": [[1, 0], [0, 1]],
            "per_class_accuracy": {"yes": acc},
        }

    gmm_dir = runs / "gmm_hmm_s42_20261124_001553"
    (gmm_dir / "eval").mkdir(parents=True)
    (gmm_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "experiment": "gmm_hmm",
                "val_accuracy": 0.838,
                "total_train_sec": 300.0,
            }
        ),
        encoding="utf-8",
    )
    (gmm_dir / "resource_metrics.json").write_text(
        json.dumps({"device": "cpu", "rss_self_mib": 12000.0}),
        encoding="utf-8",
    )
    (gmm_dir / "eval" / "eval_summary.json").write_text(
        json.dumps(
            {
                "model_name": "gmm_hmm",
                "protocol": "35class",
                "num_samples": 100,
                "conditions": [
                    _cond("clean", "clean", None, 0.82, 0.24),
                    _cond("indomain_snr_20db", "indomain", 20.0, 0.78, 0.30),
                    _cond("indomain_snr_0db", "indomain", 0.0, 0.45, 0.62),
                    _cond("ood_snr_20db", "ood", 20.0, 0.85, 0.20),
                ],
            }
        ),
        encoding="utf-8",
    )
    (gmm_dir / "eval" / "resource_metrics.json").write_text(
        json.dumps(
            {
                "device": "cpu",
                "total_eval_wall_sec": 240.0,
                "latency_b1": {"median_ms": 18.0},
                "latency_b256": {"median_ms": 500.0},
            }
        ),
        encoding="utf-8",
    )

    mel_dir = runs / "mel_conformer_s42_20261124_003027"
    (mel_dir / "eval").mkdir(parents=True)
    (mel_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "experiment": "mel_conformer",
                "frontend": "log_mel",
                "device": "mps",
                "best_val_acc": 0.949,
                "total_wall_sec": 1800.0,
            }
        ),
        encoding="utf-8",
    )
    (mel_dir / "resource_metrics.json").write_text(
        json.dumps(
            {
                "device": "mps",
                "rss_self_mib": 3600.0,
                "mps_memory_mib": {"driver_allocated_mib": 3200.0},
            }
        ),
        encoding="utf-8",
    )
    (mel_dir / "eval" / "eval_summary.json").write_text(
        json.dumps(
            {
                "model_name": "mel_conformer",
                "protocol": "35class",
                "num_samples": 100,
                "conditions": [
                    _cond("clean", "clean", None, 0.93, 0.10),
                    _cond("indomain_snr_20db", "indomain", 20.0, 0.95, 0.08),
                    _cond("indomain_snr_0db", "indomain", 0.0, 0.86, 0.15),
                    _cond("ood_snr_0db", "ood", 0.0, 0.84, 0.18),
                ],
            }
        ),
        encoding="utf-8",
    )
    (mel_dir / "eval" / "resource_metrics.json").write_text(
        json.dumps(
            {
                "device": "mps",
                "total_eval_wall_sec": 12.0,
                "latency_b1": {"median_ms": 2.0},
                "latency_b256": {"median_ms": 12.5},
            }
        ),
        encoding="utf-8",
    )


def test_build_report_payload_synthetic_and_deterministic(
    tmp_path: Path,
) -> None:
    br = _load_build_report()
    _seed_synthetic_repo(tmp_path)

    p1 = br.build_report_payload(
        tmp_path,
        runs_dir=tmp_path / "runs",
        generated_at="2026-11-26T12:00:00Z",
    )
    p2 = br.build_report_payload(
        tmp_path,
        runs_dir=tmp_path / "runs",
        generated_at="2026-11-26T12:00:00Z",
    )
    assert p1 == p2
    dumped = json.dumps(p1)
    assert "confusion_matrix" not in dumped
    assert "per_class_accuracy" not in dumped

    assert p1["meta"]["models_evaluated_count"] == 2
    assert p1["model_comparison"]["clean_acc_diff_pp"] == pytest.approx(11.0)
    assert p1["model_comparison"]["indomain_0db_diff_pp"] == pytest.approx(41.0)
    assert p1["model_comparison"]["b1_speedup"] == pytest.approx(9.0)

    titles = [a["title"] for a in p1["anomalies"]]
    assert any("indomain_snr_20db outperforms Clean" in t for t in titles)
    assert any("ood_snr_20db outperforms Clean" in t for t in titles)

    budget = p1["phases"][0]["compute_budget"]
    assert "5.00 min train + 4.00 min eval (cpu)" in budget[0]["cost"]
    assert "30.00 min train + 0.20 min eval (mps)" in budget[1]["cost"]


def test_build_report_payload_resilient_on_empty_repo(tmp_path: Path) -> None:
    br = _load_build_report()
    payload = br.build_report_payload(
        tmp_path, generated_at="2026-11-26T12:00:00Z"
    )
    assert payload["sessions"] == []
    assert payload["latest_models"] == {}
    assert payload["phases"][0]["compute_budget"][0]["cost"] == (
        "pending GMM-HMM run"
    )
    rendered = br.render_report_html(payload)
    assert "<!DOCTYPE html>" in rendered
    assert "tab-axis-experiment" in rendered


def test_local_notes_privacy_opt_in(tmp_path: Path) -> None:
    br = _load_build_report()
    docs = tmp_path / "docs"
    docs.mkdir(parents=True)
    secret = "SECRET_HUMAN_NOTE_TOKEN_98765"
    (docs / "experiment_notes.md").write_text(secret, encoding="utf-8")

    payload_priv = br.build_report_payload(
        tmp_path, generated_at="2026-11-26T12:00:00Z"
    )
    assert payload_priv["local_notes"] == {}
    assert secret not in br.render_report_html(payload_priv)

    payload_opt_in = br.build_report_payload(
        tmp_path,
        generated_at="2026-11-26T12:00:00Z",
        include_local_notes=True,
    )
    assert payload_opt_in["local_notes"]["experiment_notes.md"] == secret
    assert secret in br.render_report_html(payload_opt_in)


def test_cli_writes_html_and_json_outputs(tmp_path: Path) -> None:
    _seed_synthetic_repo(tmp_path)
    out_html = tmp_path / "out" / "report.html"
    out_json = tmp_path / "out" / "report.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--repo-root",
            str(tmp_path),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--output",
            str(out_html),
            "--json-out",
            str(out_json),
            "--timestamp",
            "2026-11-26T12:00:00Z",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_html.is_file()
    assert out_json.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["meta"]["generated_at"] == "2026-11-26T12:00:00Z"


def test_static_html_audit_and_index_link() -> None:
    rec = _parse_html_file(REPORT_HTML)
    ids = [n["id"] for n in rec.nodes if n["id"]]
    assert len(ids) == len(set(ids)), "Duplicate HTML IDs found in report.html"

    for axis in ("experiment", "phase", "session"):
        assert f"tab-axis-{axis}" in ids
        assert f"panel-axis-{axis}" in ids

    json_scripts = [s for s in rec.scripts if s["id"] == "report-data"]
    assert len(json_scripts) == 1
    payload = json.loads(json_scripts[0]["text"])
    assert payload["local_notes"] == {}
    assert len(payload["experiments"]) == 6
    assert len(payload["phases"]) == 2
    assert len(payload["sessions"]) >= 2

    js_scripts = [s for s in rec.scripts if s["type"] != "application/json"]
    assert js_scripts
    for scr in js_scripts:
        assert not re.search(r"\bvar\s+", scr["text"]), (
            "Use const/let instead of var in docs/report.html"
        )

    idx_rec = _parse_html_file(INDEX_HTML)
    link_nodes = [n for n in idx_rec.nodes if n["id"] == "link-adhoc-report"]
    assert len(link_nodes) == 1
    assert link_nodes[0]["attrs"].get("href") == "report.html"


def test_report_js_tabs_charts_filters_and_theme() -> None:
    node_bin = shutil.which("node")
    assert node_bin is not None, "node runtime required for JS DOM tests"
    rec = _parse_html_file(REPORT_HTML)
    inline_js = "\n".join(
        s["text"] for s in rec.scripts if s["type"] != "application/json"
    )
    nodes_json = json.dumps(rec.nodes)

    harness = f"""
const vm = require('vm');
const RAW_NODES = {nodes_json};
const consoleErrors = [];
const uncaught = [];

function makeClassList(initial) {{
  const set = new Set(initial || []);
  return {{
    add: (...xs) => xs.forEach((x) => set.add(x)),
    remove: (...xs) => xs.forEach((x) => set.delete(x)),
    contains: (x) => set.has(x),
    toggle: (x, force) => {{
      if (force === undefined) {{
        if (set.has(x)) {{ set.delete(x); return false; }}
        set.add(x); return true;
      }}
      if (force) set.add(x); else set.delete(x);
      return !!force;
    }},
    toString: () => Array.from(set).join(' '),
  }};
}}

function makeEl(tag, id, classes, attrs, text) {{
  const el = {{
    tagName: String(tag || 'div').toUpperCase(),
    nodeName: String(tag || 'div').toUpperCase(),
    id: id || '',
    attrs: Object.assign({{}}, attrs || {{}}),
    children: [],
    parentNode: null,
    style: {{}},
    listeners: {{}},
    _text: text || '',
    get firstChild() {{ return this.children[0] || null; }},
    get textContent() {{
      if (this.children.length === 0) return this._text;
      return this._text + this.children.map((c) => c.textContent).join('');
    }},
    set textContent(v) {{
      this.children = [];
      this._text = String(v);
    }},
    appendChild(c) {{
      c.parentNode = this;
      this.children.push(c);
      return c;
    }},
    removeChild(c) {{
      const i = this.children.indexOf(c);
      if (i >= 0) this.children.splice(i, 1);
      return c;
    }},
    setAttribute(k, v) {{
      this.attrs[k] = String(v);
      if (k === 'id') this.id = String(v);
      if (k === 'class' || k === 'className') {{
        this.classList = makeClassList(String(v).split(/\\s+/).filter(Boolean));
      }}
    }},
    getAttribute(k) {{
      if (k === 'class') return this.classList.toString();
      return Object.prototype.hasOwnProperty.call(this.attrs, k)
        ? this.attrs[k]
        : null;
    }},
    addEventListener(t, fn) {{
      (this.listeners[t] = this.listeners[t] || []).push(fn);
    }},
    dispatchEvent(ev) {{
      const e = ev || {{}};
      e.target = e.target || this;
      e.preventDefault = e.preventDefault || (() => {{}});
      (this.listeners[e.type] || []).forEach((fn) => fn(e));
    }},
    click() {{ this.dispatchEvent({{ type: 'click' }}); }},
    focus() {{}},
    scrollIntoView() {{}},
  }};
  el.classList = makeClassList(classes || []);
  return el;
}}

const byIdx = new Map();
RAW_NODES.forEach((n) => {{
  const el = makeEl(n.tag, n.id, n.classes, n.attrs, n.text);
  byIdx.set(n.idx, el);
}});
RAW_NODES.forEach((n) => {{
  const el = byIdx.get(n.idx);
  n.children.forEach((cid) => el.appendChild(byIdx.get(cid)));
}});

const rootEl = Array.from(byIdx.values()).find((e) => e.tagName === 'BODY')
  || makeEl('body', '', [], {{}}, '');
const htmlEl = Array.from(byIdx.values()).find((e) => e.tagName === 'HTML')
  || makeEl('html', '', [], {{}}, '');

function walkTree(node, acc) {{
  acc.push(node);
  (node.children || []).forEach((c) => walkTree(c, acc));
  return acc;
}}

function queryAll(sel) {{
  const all = walkTree(rootEl, []);
  const mVal = sel.match(/^\\[([^=\\]]+)="([^"]+)"\\]$/);
  if (mVal) {{
    return all.filter((e) => e.getAttribute(mVal[1]) === mVal[2]);
  }}
  const mAttr = sel.match(/^\\[([^=\\]]+)\\]$/);
  if (mAttr) {{
    return all.filter((e) => e.getAttribute(mAttr[1]) !== null);
  }}
  if (sel.startsWith('#')) {{
    return all.filter((e) => e.id === sel.slice(1));
  }}
  return [];
}}

const store = new Map();
const win = {{
  location: {{ hash: '' }},
  matchMedia: () => ({{ matches: false }}),
  localStorage: {{
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
  }},
  getComputedStyle: () => ({{ getPropertyValue: () => '#2563eb' }}),
  addEventListener: () => {{}},
  dispatchEvent: () => {{}},
}};

const doc = {{
  documentElement: htmlEl,
  body: rootEl,
  createElement: (t) => makeEl(t, '', [], {{}}, ''),
  createElementNS: (_ns, t) => makeEl(t, '', [], {{}}, ''),
  createTextNode: (t) => makeEl('#text', '', [], {{}}, String(t)),
  getElementById: (id) => walkTree(rootEl, []).find((e) => e.id === id) || null,
  querySelectorAll: queryAll,
  addEventListener: () => {{}},
}};

const ctx = vm.createContext({{
  window: win,
  document: doc,
  localStorage: win.localStorage,
  getComputedStyle: win.getComputedStyle,
  console: {{
    log: () => {{}},
    error: (...xs) => consoleErrors.push(xs.join(' ')),
  }},
  Event: function(t) {{ this.type = t; }},
  JSON, Math, Array, Object, String, Number, Boolean, Set, Map,
}});

try {{
  vm.runInContext({json.dumps(inline_js)}, ctx);
}} catch (err) {{
  uncaught.push(String(err && err.stack ? err.stack : err));
}}

const ui = win.SpeechReportUI;
const getById = (id) => doc.getElementById(id);
const snrSvg1 = getById('svg-snr-chart');
const mpSvg1 = getById('svg-mp-chart');
const perfSvg1 = getById('svg-perf-chart');
const initTab = getById('tab-axis-experiment').getAttribute('aria-selected');
const initPhaseHidden = getById('panel-axis-phase')
  .classList.contains('hidden');

getById('tab-axis-phase').click();
const phaseSelected = getById('tab-axis-phase').getAttribute('aria-selected');
const phaseHiddenAfter = getById('panel-axis-phase')
  .classList.contains('hidden');
const hashPhase = win.location.hash;

getById('tab-axis-phase').dispatchEvent(
  {{ type: 'keydown', key: 'ArrowRight' }}
);
const sessionSelectedKey = getById('tab-axis-session')
  .getAttribute('aria-selected');

getById('tab-axis-experiment').click();
queryAll('[data-snr-domain="ood"]')[0].click();
const snrLabelOod = getById('svg-snr-chart').getAttribute('aria-label');

queryAll('[data-mp-cond="indomain_snr_0db"]')[0].click();
const mpLabel0db = getById('svg-mp-chart').getAttribute('aria-label');

const allCardCount = doc.getElementById('exp-cards').children.length;
queryAll('[data-exp-filter="done"]')[0].click();
const doneCardCount = doc.getElementById('exp-cards').children.length;

doc.getElementById('tab-axis-session').click();
const totalSess = doc.getElementById('session-cards').children.length;
const exp1TagBtn = queryAll('[data-session-tag="EXP1"]')[0];
exp1TagBtn.click();
const filteredSess = doc.getElementById('session-cards').children.length;

doc.getElementById('btn-theme-toggle').click();
const darkOn = doc.documentElement.classList.contains('dark');
const savedTheme = win.localStorage.getItem('speech_guide_theme_v1');

console.log(JSON.stringify({{
  consoleErrors,
  uncaught,
  hasSnrSvg: !!snrSvg1,
  hasMpSvg: !!mpSvg1,
  hasPerfSvg: !!perfSvg1,
  initTab,
  initPhaseHidden,
  phaseSelected,
  phaseHiddenAfter,
  hashPhase,
  sessionSelectedKey,
  snrLabelOod,
  mpLabel0db,
  allCardCount,
  doneCardCount,
  totalSess,
  filteredSess,
  darkOn,
  savedTheme,
  uiState: ui.getState(),
}}));
"""
    proc = subprocess.run(
        [node_bin, "-e", harness],
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["consoleErrors"] == []
    assert out["uncaught"] == []
    assert out["hasSnrSvg"] is True
    assert out["hasMpSvg"] is True
    assert out["hasPerfSvg"] is True
    assert out["initTab"] == "true"
    assert out["initPhaseHidden"] is True
    assert out["phaseSelected"] == "true"
    assert out["phaseHiddenAfter"] is False
    assert out["hashPhase"] == "#view=phase"
    assert out["sessionSelectedKey"] == "true"
    assert "ood" in out["snrLabelOod"]
    assert "indomain_snr_0db" in out["mpLabel0db"]
    assert out["allCardCount"] == 6
    assert 0 < out["doneCardCount"] < out["allCardCount"]
    assert out["filteredSess"] >= 1
    assert out["filteredSess"] <= out["totalSess"]
    assert out["darkOn"] is True
    assert out["savedTheme"] == "dark"


def test_report_chrome_headless_smoke(tmp_path: Path) -> None:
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
            f"{REPORT_HTML.as_uri()}#view=experiment",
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
    assert 'id="svg-snr-chart"' in proc.stdout
    assert 'id="svg-mp-chart"' in proc.stdout
    assert 'id="svg-perf-chart"' in proc.stdout
