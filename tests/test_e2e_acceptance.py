"""Opaque-box Tiers 1-4 E2E acceptance suite for Exp 1 and Voice Snake."""

from __future__ import annotations

import importlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
from collections import deque
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
_WORKTREE_SRC = (REPO_ROOT / "src").resolve()
_WORKTREE_SRC_STR = str(_WORKTREE_SRC)
if not sys.path or sys.path[0] != _WORKTREE_SRC_STR:
    sys.path[:] = [
        _WORKTREE_SRC_STR,
        *[p for p in sys.path if p != _WORKTREE_SRC_STR],
    ]
_stale_speech_kws = [
    k
    for k, mod in list(sys.modules.items())
    if (k == "speech_kws" or k.startswith("speech_kws."))
    and (
        not getattr(mod, "__file__", None)
        or not Path(str(mod.__file__)).resolve().is_relative_to(_WORKTREE_SRC)
    )
]
if _stale_speech_kws:
    for _mod in [
        k
        for k in list(sys.modules)
        if k == "speech_kws" or k.startswith("speech_kws.")
    ]:
        del sys.modules[_mod]
    importlib.invalidate_caches()

from speech_kws.data.constants import (  # noqa: E402
    CLASSES_35,
    CLIP_SAMPLES,
    SAMPLE_RATE,
    SNR_LEVELS_DB,
    TEST_INDOMAIN_NOISE_FILES,
    TRAIN_NOISE_FILES,
)
from speech_kws.data.manifests import save_all_manifests  # noqa: E402
from speech_kws.data.noise import mix_at_snr  # noqa: E402
from speech_kws.data.ram_cache import (  # noqa: E402
    build_or_load_split_cache,
    load_wav_int16_fixed,
)
from speech_kws.features.classical import (  # noqa: E402
    extract_lpcc,
    extract_plp,
)
from speech_kws.features.mel import extract_log_mel  # noqa: E402
from speech_kws.features.mfcc import extract_mfcc_39  # noqa: E402
from speech_kws.models import (  # noqa: E402
    ConformerKWS,
    LogMelFrontend,
    SincNetFrontend,
)
from speech_kws.utils.config import load_config, save_config  # noqa: E402

for _pkg_name in (
    "speech_kws",
    "speech_kws.models",
    "speech_kws.models.conformer",
    "speech_kws.utils.config",
):
    _mod_file = getattr(sys.modules[_pkg_name], "__file__", None)
    assert _mod_file is not None and (
        Path(_mod_file).resolve().is_relative_to(_WORKTREE_SRC)
    ), f"{_pkg_name} leaked from {_mod_file}"

pytestmark = pytest.mark.e2e
NODE_BIN = shutil.which("node") or "/usr/local/bin/node"
GIT_BIN = (
    "/Library/Developer/CommandLineTools/usr/bin/git"
    if Path("/Library/Developer/CommandLineTools/usr/bin/git").is_file()
    else (shutil.which("git") or "git")
)
SNAKE_COMMANDS: tuple[str, ...] = ("up", "down", "left", "right", "stop", "go")
EXPECTED_CONDITIONS: tuple[str, ...] = (
    "clean",
    "indomain_snr_20db",
    "indomain_snr_10db",
    "indomain_snr_5db",
    "indomain_snr_0db",
    "indomain_snr_m5db",
    "ood_snr_20db",
    "ood_snr_10db",
    "ood_snr_5db",
    "ood_snr_0db",
    "ood_snr_m5db",
)


def _require_mps() -> None:
    """Gate MPS tests by availability unless strict MPS flag is set."""
    if torch.backends.mps.is_available():
        return
    if os.environ.get("SPEECH_KWS_REQUIRE_MPS") == "1":
        pytest.fail(
            "SPEECH_KWS_REQUIRE_MPS=1 but torch.backends.mps.is_available() "
            "is False."
        )
    pytest.skip("MPS unavailable in sandboxed/non-MPS environment.")


def _resolve_data_root() -> Path:
    env_val = os.environ.get("SPEECH_KWS_DATA_ROOT")
    return Path(env_val) if env_val else REPO_ROOT / "data"


def _resolve_runs_root() -> Path:
    env_val = os.environ.get("SPEECH_KWS_RUNS_ROOT")
    return Path(env_val) if env_val else REPO_ROOT / "runs"


def _require_real_artifacts() -> tuple[Path, Path]:
    """Skip real GSC/runs checks unless present or strictly required."""
    data_root = _resolve_data_root()
    runs_root = _resolve_runs_root()
    strict = os.environ.get("SPEECH_KWS_REQUIRE_ARTIFACTS") == "1"

    required_data = [
        data_root / "manifests" / "gsc_v2_manifest.csv",
        data_root / "manifests" / "noise_manifest.json",
        data_root / "manifests" / "eval_noise_schedule.csv",
        data_root / "cache" / "test_int16.npy",
    ]
    gmm_dirs = sorted(runs_root.glob("gmm_hmm*")) if runs_root.is_dir() else []
    conf_dirs = (
        sorted(runs_root.glob("mel_conformer*")) if runs_root.is_dir() else []
    )
    missing: list[str] = [str(p) for p in required_data if not p.is_file()]
    if not gmm_dirs:
        missing.append(f"{runs_root}/gmm_hmm*")
    if not conf_dirs:
        missing.append(f"{runs_root}/mel_conformer*")

    if missing:
        msg = f"Missing real corpus/run artifacts: {', '.join(missing)}"
        if strict:
            pytest.fail(f"SPEECH_KWS_REQUIRE_ARTIFACTS=1: {msg}")
        pytest.skip(msg)
    return data_root, runs_root


def _make_tone_waveform(
    word: str,
    seed_offset: int = 0,
    amp: float = 0.25,
) -> np.ndarray:
    """Create a deterministic 16 kHz 1.0 s float32 signal per keyword."""
    idx = CLASSES_35.index(word) if word in CLASSES_35 else 0
    t = np.arange(CLIP_SAMPLES, dtype=np.float32) / float(SAMPLE_RATE)
    f0 = 220.0 + float(idx) * 45.0 + float(seed_offset) * 7.0
    env = np.exp(-((t - 0.45) ** 2) / (2.0 * 0.16**2)).astype(np.float32)
    sig = (
        0.7 * np.sin(2.0 * np.pi * f0 * t)
        + 0.3 * np.sin(2.0 * np.pi * (2.3 * f0) * t)
    ).astype(np.float32)
    rng = np.random.default_rng(10_000 + idx * 31 + seed_offset)
    noise = rng.normal(0.0, 0.01, size=CLIP_SAMPLES).astype(np.float32)
    return np.clip(amp * env * sig + noise, -0.95, 0.95).astype(np.float32)


def _make_wav_bytes(
    samples: np.ndarray, sample_rate: int = SAMPLE_RATE
) -> bytes:
    """Encode a 1D float32 waveform into 16-bit PCM WAV bytes."""
    buf = io.BytesIO()
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    sf.write(buf, pcm, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _write_pcm16_wav(
    path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    sf.write(path, pcm, sample_rate, format="WAV", subtype="PCM_16")


def _build_synthetic_micro_corpus(tmp_root: Path) -> dict[str, Path]:
    """Create a 35-class GSC-like micro-corpus, manifests, and RAM cache."""
    data_root = tmp_root / "data"
    gsc_dir = data_root / "raw" / "speech_commands_v0.02"
    demand_dir = data_root / "raw" / "demand"
    manifests_dir = data_root / "manifests"
    cache_dir = data_root / "cache"

    val_lines: list[str] = []
    test_lines: list[str] = []
    for word in CLASSES_35:
        for train_i in range(2):
            rel = f"{word}/spkTrain{train_i}_nohash_{train_i}.wav"
            _write_pcm16_wav(
                gsc_dir / rel, _make_tone_waveform(word, seed_offset=train_i)
            )
        val_rel = f"{word}/spkVal0_nohash_0.wav"
        _write_pcm16_wav(
            gsc_dir / val_rel, _make_tone_waveform(word, seed_offset=10)
        )
        val_lines.append(val_rel)

        test_rel = f"{word}/spkTest0_nohash_0.wav"
        _write_pcm16_wav(
            gsc_dir / test_rel, _make_tone_waveform(word, seed_offset=20)
        )
        test_lines.append(test_rel)

    (gsc_dir / "validation_list.txt").write_text(
        "\n".join(val_lines) + "\n", encoding="utf-8"
    )
    (gsc_dir / "testing_list.txt").write_text(
        "\n".join(test_lines) + "\n", encoding="utf-8"
    )

    bg_dir = gsc_dir / "_background_noise_"
    rng = np.random.default_rng(777)
    for idx, fname in enumerate(
        [*TRAIN_NOISE_FILES, *TEST_INDOMAIN_NOISE_FILES]
    ):
        noise = (0.08 * rng.normal(0.0, 1.0, size=CLIP_SAMPLES * 2)).astype(
            np.float32
        )
        noise[0] = np.float32(0.01 * (idx + 1))
        _write_pcm16_wav(bg_dir / fname, noise)

    for idx, pack in enumerate(("STRAFFIC", "PCAFETER")):
        noise = (0.09 * rng.normal(0.0, 1.0, size=CLIP_SAMPLES * 2)).astype(
            np.float32
        )
        noise[0] = np.float32(-0.02 * (idx + 1))
        _write_pcm16_wav(demand_dir / pack / "ch01.wav", noise)

    save_all_manifests(
        gsc_dir=gsc_dir,
        demand_dir=demand_dir,
        manifests_dir=manifests_dir,
        data_root=data_root,
        seed=42,
    )
    import pandas as pd

    manifest_df = pd.read_csv(manifests_dir / "gsc_v2_manifest.csv")
    for split in ("train", "val", "test"):
        build_or_load_split_cache(
            manifest_df=manifest_df,
            split=split,
            gsc_dir=gsc_dir,
            cache_dir=cache_dir,
            force=True,
        )

    return {
        "data_root": data_root,
        "gsc_dir": gsc_dir,
        "demand_dir": demand_dir,
        "manifests_dir": manifests_dir,
        "cache_dir": cache_dir,
        "runs_root": tmp_root / "runs",
    }


def _write_tmp_config(
    src_cfg: Path,
    dst_cfg: Path,
    tmp_root: Path,
    updates: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Resolve a repo YAML config and redirect paths to tmp_root."""
    cfg = load_config(src_cfg)
    cfg["paths"] = {
        "data_root": str(tmp_root / "data"),
        "gsc_dir": str(tmp_root / "data" / "raw" / "speech_commands_v0.02"),
        "demand_dir": str(tmp_root / "data" / "raw" / "demand"),
        "manifests_dir": str(tmp_root / "data" / "manifests"),
        "cache_dir": str(tmp_root / "data" / "cache"),
        "runs_root": str(tmp_root / "runs"),
        "figures_dir": str(tmp_root / "figures"),
    }
    if updates:
        for sec, kv in updates.items():
            target = cfg.setdefault(sec, {})
            for k, v in kv.items():
                if isinstance(v, dict) and isinstance(target.get(k), dict):
                    target[k].update(v)
                else:
                    target[k] = v
    return save_config(cfg, dst_cfg)


def _subprocess_env(tmp_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{prev}" if prev else src_path
    mpl_dir = tmp_root / ".mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env["MPLCONFIGDIR"] = str(mpl_dir)
    return env


def _run_cli(
    script_rel: str,
    args: list[str],
    cwd: Path,
    tmp_root: Path,
) -> subprocess.CompletedProcess[str]:
    script_path = REPO_ROOT / script_rel
    assert script_path.is_file(), (
        f"Missing deliverable CLI script: {script_rel}"
    )
    return subprocess.run(
        [sys.executable, str(script_path), *args],
        cwd=cwd,
        env=_subprocess_env(tmp_root),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _find_checkpoint_in_run(run_dir: Path, prefer: tuple[str, ...]) -> Path:
    """Locate saved model checkpoint inside a run directory."""
    for name in prefer:
        for cand in (run_dir / "checkpoints" / name, run_dir / name):
            if cand.is_file():
                return cand
    for ext in ("*.joblib", "*.pkl", "*.pickle", "*.pt", "*.pth"):
        matches = sorted(run_dir.rglob(ext))
        if matches:
            return matches[0]
    raise AssertionError(f"No checkpoint artifact found under {run_dir}")


def _assert_eval_outputs_schema(
    eval_dir: Path,
    expected_num_samples: int,
    expected_model_substr: str | None = None,
) -> dict[str, Any]:
    """Verify eval_summary.json, preds_*.npz, and resource_metrics.json."""
    summary_path = eval_dir / "eval_summary.json"
    assert summary_path.is_file(), f"Missing {summary_path}"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["protocol"] == "35class"
    assert summary["num_samples"] == expected_num_samples
    if expected_model_substr is not None:
        assert expected_model_substr in summary["model_name"].lower()

    conds = summary["conditions"]
    cond_names = [c["condition"] for c in conds]
    assert cond_names == list(EXPECTED_CONDITIONS)

    for entry in conds:
        assert 0.0 <= float(entry["accuracy"]) <= 1.0
        assert 0.0 <= float(entry["macro_f1"]) <= 1.0
        assert np.isfinite(entry["accuracy"])
        assert np.isfinite(entry["macro_f1"])
        cm = np.asarray(entry["confusion_matrix"], dtype=np.int64)
        assert cm.shape == (35, 35)
        assert int(cm.sum()) == expected_num_samples
        assert "tree_vs_three" in entry["minimal_pairs"]
        assert len(entry["per_class_accuracy"]) == 35

        npz_path = eval_dir / f"preds_{entry['condition']}.npz"
        assert npz_path.is_file(), f"Missing {npz_path}"
        with np.load(npz_path) as data:
            assert set(data.files) >= {"y_true", "y_pred", "logits"}
            assert data["logits"].dtype == np.float16
            assert np.all(np.isfinite(data["logits"])), (
                f"Non-finite float16 logits in {npz_path}"
            )
            assert data["logits"].shape == (expected_num_samples, 35)

    res_path = eval_dir / "resource_metrics.json"
    assert res_path.is_file(), f"Missing {res_path}"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    res_dump = json.dumps(res).lower()
    assert "rss" in res_dump or "memory" in res_dump
    assert "median_ms" in res_dump or "latency" in res_dump
    return summary


# ---------------------------------------------------------------------------
# HTML / Node vm Web UI Harness
# ---------------------------------------------------------------------------


class _DOMExtractor(HTMLParser):
    """Parse docs/index.html into a DOM tree + extracted inline scripts."""

    _VOID_TAGS = frozenset(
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

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nodes: list[dict[str, Any]] = [
            {
                "idx": 0,
                "tag": "document",
                "attrs": {},
                "parent": -1,
                "children": [],
                "text": "",
            }
        ]
        self._stack: list[int] = [0]
        self.all_ids: list[str] = []
        self.scripts: list[str] = []
        self._in_inline_script = False
        self._cur_script: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attr_map = {k: (v if v is not None else "") for k, v in attrs}
        if "id" in attr_map:
            self.all_ids.append(attr_map["id"])
        parent_idx = self._stack[-1]
        node_idx = len(self.nodes)
        self.nodes.append(
            {
                "idx": node_idx,
                "tag": tag.lower(),
                "attrs": attr_map,
                "parent": parent_idx,
                "children": [],
                "text": "",
            }
        )
        self.nodes[parent_idx]["children"].append(node_idx)

        if tag.lower() == "script" and "src" not in attr_map:
            self._in_inline_script = True
            self._cur_script = []

        if tag.lower() not in self._VOID_TAGS:
            self._stack.append(node_idx)

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low == "script" and self._in_inline_script:
            self.scripts.append("".join(self._cur_script))
            self._cur_script = []
            self._in_inline_script = False
        for pos in range(len(self._stack) - 1, 0, -1):
            if self.nodes[self._stack[pos]]["tag"] == low:
                del self._stack[pos:]
                break

    def handle_data(self, data: str) -> None:
        if self._in_inline_script:
            self._cur_script.append(data)
        elif self._stack:
            self.nodes[self._stack[-1]]["text"] += data


def _parse_docs_index() -> _DOMExtractor:
    html_path = REPO_ROOT / "docs" / "index.html"
    assert html_path.is_file(), f"Missing {html_path}"
    parser = _DOMExtractor()
    parser.feed(html_path.read_text(encoding="utf-8"))
    parser.close()
    return parser


def _run_node_web_harness(
    js_test_code: str,
    *,
    media_mode: str = "denied",
) -> dict[str, Any]:
    """Execute docs/index.html scripts in Node vm with DOM/clock shims."""
    parsed = _parse_docs_index()
    combined_script = "\n;\n".join(parsed.scripts)
    dom_payload = json.dumps(parsed.nodes)
    runner_js = f"""
const vm = require('vm');
const assert = require('assert');
const rawNodes = {dom_payload};
const pageScript = {json.dumps(combined_script)};
const mediaMode = {json.dumps(media_mode)};

const errors = [];
const warnings = [];
const uncaught = [];
let trackStopCalls = 0;

// Deterministic virtual clock
let nowMs = 10000;
let nextTimerId = 1;
const timers = new Map();
const clock = {{
  now() {{ return nowMs; }},
  advance(ms) {{
    const target = nowMs + ms;
    while (true) {{
      let soonest = null;
      for (const [id, t] of timers.entries()) {{
        if (t.fireAt <= target && (!soonest || t.fireAt < soonest.fireAt)) {{
          soonest = {{ id, ...t }};
        }}
      }}
      if (!soonest) break;
      nowMs = soonest.fireAt;
      if (soonest.interval) {{
        const entry = timers.get(soonest.id);
        if (entry) entry.fireAt = nowMs + entry.delay;
      }} else {{
        timers.delete(soonest.id);
      }}
      soonest.fn();
    }}
    nowMs = target;
  }}
}};

function setTimeoutShim(fn, delay = 0) {{
  const id = nextTimerId++;
  timers.set(id, {{ fn, delay: Math.max(0, Number(delay) || 0),
                    fireAt: nowMs + Math.max(0, Number(delay) || 0),
                    interval: false }});
  return id;
}}
function clearTimeoutShim(id) {{ timers.delete(id); }}
function setIntervalShim(fn, delay = 10) {{
  const id = nextTimerId++;
  const d = Math.max(1, Number(delay) || 10);
  timers.set(id, {{ fn, delay: d, fireAt: nowMs + d, interval: true }});
  return id;
}}
function clearIntervalShim(id) {{ timers.delete(id); }}

const noopCtx = new Proxy({{}}, {{
  get(t, prop) {{
    if (prop === 'canvas') return null;
    if (!(prop in t)) t[prop] = (..._args) => ({{ width: 10 }});
    return t[prop];
  }}
}});

function makeClassList(el) {{
  const set = new Set((el._attrs.class || '').split(/\\s+/).filter(Boolean));
  const sync = () => {{ el._attrs.class = Array.from(set).join(' '); }};
  return {{
    add(...cls) {{ cls.forEach((c) => set.add(c)); sync(); }},
    remove(...cls) {{ cls.forEach((c) => set.delete(c)); sync(); }},
    toggle(c, force) {{
      if (force === undefined) {{
        if (set.has(c)) {{ set.delete(c); sync(); return false; }}
        set.add(c); sync(); return true;
      }}
      if (force) set.add(c); else set.delete(c);
      sync();
      return !!force;
    }},
    contains(c) {{ return set.has(c); }},
  }};
}}

function matchSingle(el, part) {{
  if (!el || !el.tagName) return false;
  let rem = part.trim();
  if (!rem) return true;
  const tagM = rem.match(/^([a-zA-Z0-9_-]+)/);
  if (tagM) {{
    if (el.tagName.toLowerCase() !== tagM[1].toLowerCase()) return false;
    rem = rem.slice(tagM[1].length);
  }}
  while (rem.length > 0) {{
    if (rem[0] === '#') {{
      const m = rem.match(/^#([a-zA-Z0-9_-]+)/);
      if (!m || el.id !== m[1]) return false;
      rem = rem.slice(m[0].length);
    }} else if (rem[0] === '.') {{
      const m = rem.match(/^\\.([a-zA-Z0-9_-]+)/);
      if (!m || !el.classList.contains(m[1])) return false;
      rem = rem.slice(m[0].length);
    }} else if (rem[0] === '[') {{
      const m = rem.match(/^\\[([^=\\]]+)(?:=["']?([^"'\\]]*)["']?)?\\]/);
      if (!m) return false;
      const attrVal = el.getAttribute(m[1]);
      if (m[2] !== undefined ? attrVal !== m[2] : attrVal === null) {{
        return false;
      }}
      rem = rem.slice(m[0].length);
    }} else {{
      return false;
    }}
  }}
  return true;
}}

function matchesSelector(el, sel) {{
  const groups = sel.split(',').map((s) => s.trim()).filter(Boolean);
  return groups.some((grp) => {{
    const parts = grp.split(/\\s+/).filter(Boolean);
    const tail = parts[parts.length - 1];
    if (!parts.length || !matchSingle(el, tail)) return false;
    let cur = el.parentElement;
    for (let i = parts.length - 2; i >= 0; i--) {{
      while (cur && !matchSingle(cur, parts[i])) cur = cur.parentElement;
      if (!cur) return false;
      cur = cur.parentElement;
    }}
    return true;
  }});
}}

const elements = rawNodes.map((n) => ({{
  _idx: n.idx,
  tagName: n.tag.toUpperCase(),
  _attrs: {{ ...n.attrs }},
  _text: n.text || '',
  _html: '',
  _listeners: {{}},
  children: [],
  parentElement: null,
  style: {{}},
  clientWidth: 600,
  width: 600,
  height: 240,
  _value: n.attrs.value !== undefined ? n.attrs.value : '',
  checked: 'checked' in n.attrs,
  disabled: 'disabled' in n.attrs,
  files: [],
}}));

const idMap = new Map();
let activeEl = null;
let bodyElRef = null;
const _VOID_HTML_TAGS = new Set([
  'AREA', 'BASE', 'BR', 'COL', 'EMBED', 'HR', 'IMG',
  'INPUT', 'LINK', 'META', 'PARAM', 'SOURCE', 'TRACK', 'WBR'
]);

function collectText(node) {{
  if (!node.children || node.children.length === 0) return node._text || '';
  return (node._text || '') + node.children.map(collectText).join('');
}}

function decodeHtmlEntities(str) {{
  return str
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'");
}}

function syncSelectDefault(el) {{
  if (el.tagName !== 'SELECT') return;
  const opts = el.querySelectorAll('option');
  const sel = opts.find((o) => 'selected' in o._attrs) || opts[0];
  if (sel) {{
    const v = sel._attrs.value;
    el._value = v !== undefined ? v : collectText(sel);
  }}
}}

function parseAttrs(attrStr) {{
  const attrs = {{}};
  const re = /([\\w:-]+)(?:\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(attrStr)) !== null) {{
    const k = m[1];
    let v = '';
    if (m[2] !== undefined) v = m[2];
    else if (m[3] !== undefined) v = m[3];
    else if (m[4] !== undefined) v = m[4];
    attrs[k] = v;
  }}
  return attrs;
}}

function parseHtmlInto(parentEl, htmlStr) {{
  parentEl.children = [];
  parentEl._text = '';
  parentEl._html = String(htmlStr);
  const str = String(htmlStr);
  const tagRe = /<(\\/?)([a-zA-Z0-9_-]+)([^>]*)>/g;
  const stack = [parentEl];
  let lastIdx = 0;
  let m;
  while ((m = tagRe.exec(str)) !== null) {{
    if (m.index > lastIdx) {{
      const txt = decodeHtmlEntities(str.slice(lastIdx, m.index));
      const top = stack[stack.length - 1];
      top._text += txt;
    }}
    const isClose = m[1] === '/';
    const tag = m[2].toUpperCase();
    const rawAttr = m[3] || '';
    const selfClose = rawAttr.trim().endsWith('/');
    if (isClose) {{
      for (let i = stack.length - 1; i >= 1; i--) {{
        if (stack[i].tagName === tag) {{
          stack.length = i;
          break;
        }}
      }}
    }} else {{
      const cleanAttr = selfClose ? rawAttr.replace(/\\/\\s*$/, '') : rawAttr;
      const attrs = parseAttrs(cleanAttr);
      const child = createStubElement(tag);
      child._attrs = attrs;
      child.classList = makeClassList(child);
      if (attrs.value !== undefined) child._value = attrs.value;
      child.checked = 'checked' in attrs;
      child.disabled = 'disabled' in attrs;
      if (attrs.id) idMap.set(attrs.id, child);
      const top = stack[stack.length - 1];
      child.parentElement = top;
      top.children.push(child);
      if (!elements.includes(child)) elements.push(child);
      if (!selfClose && !_VOID_HTML_TAGS.has(tag)) {{
        stack.push(child);
      }}
    }}
    lastIdx = tagRe.lastIndex;
  }}
  if (lastIdx < str.length) {{
    stack[stack.length - 1]._text += decodeHtmlEntities(str.slice(lastIdx));
  }}
  syncSelectDefault(parentEl);
  for (const selNode of parentEl.querySelectorAll('select')) {{
    syncSelectDefault(selNode);
  }}
}}

function attachDomMethods(el) {{
  el.classList = makeClassList(el);
  el.dataset = new Proxy({{}}, {{
    get(_, k) {{
      const dash = String(k).replace(/[A-Z]/g, (m) => '-' + m.toLowerCase());
      return el._attrs['data-' + dash];
    }},
    set(_, k, v) {{
      const dash = String(k).replace(/[A-Z]/g, (m) => '-' + m.toLowerCase());
      el._attrs['data-' + dash] = String(v);
      return true;
    }}
  }});
  Object.defineProperty(el, 'id', {{
    get() {{ return el._attrs.id || ''; }},
    set(v) {{ el._attrs.id = String(v); idMap.set(String(v), el); }}
  }});
  Object.defineProperty(el, 'textContent', {{
    get() {{ return collectText(el); }},
    set(v) {{ el.children = []; el._html = ''; el._text = String(v); }}
  }});
  Object.defineProperty(el, 'innerHTML', {{
    get() {{
      if (el._html && el.children.length > 0) return el._html;
      return collectText(el);
    }},
    set(v) {{ parseHtmlInto(el, v); }}
  }});
  Object.defineProperty(el, 'value', {{
    get() {{ return el._value; }},
    set(v) {{ el._value = String(v); }}
  }});
  Object.defineProperty(el, 'offsetParent', {{
    get() {{
      let cur = el;
      while (cur) {{
        if (cur.classList && cur.classList.contains('hidden')) return null;
        if (cur.style && cur.style.display === 'none') return null;
        cur = cur.parentElement;
      }}
      return {{}};
    }}
  }});
  el.getAttribute = (k) => (k in el._attrs ? el._attrs[k] : null);
  el.setAttribute = (k, v) => {{
    el._attrs[k] = String(v);
    if (k === 'class') el.classList = makeClassList(el);
    if (k === 'id') idMap.set(String(v), el);
  }};
  el.removeAttribute = (k) => {{ delete el._attrs[k]; }};
  el.addEventListener = (ev, fn) => {{
    (el._listeners[ev] = el._listeners[ev] || []).push(fn);
  }};
  el.removeEventListener = (ev, fn) => {{
    if (!el._listeners[ev]) return;
    el._listeners[ev] = el._listeners[ev].filter((f) => f !== fn);
  }};
  el.dispatchEvent = (evt) => {{
    const evObj = typeof evt === 'string' ? {{ type: evt }} : evt;
    if (!evObj.target) evObj.target = el;
    if (!evObj.preventDefault) {{
      evObj.preventDefault = () => {{ evObj.defaultPrevented = true; }};
    }}
    if (!evObj.stopPropagation) evObj.stopPropagation = () => {{}};
    (el._listeners[evObj.type] || []).slice().forEach((fn) => fn(evObj));
    return !evObj.defaultPrevented;
  }};
  el.click = () => el.dispatchEvent({{ type: 'click' }});
  el.focus = () => {{ activeEl = el; }};
  el.blur = () => {{ if (activeEl === el) activeEl = bodyElRef; }};
  el.getContext = () => noopCtx;
  el.closest = (sel) => {{
    let cur = el;
    while (cur) {{
      if (matchesSelector(cur, sel)) return cur;
      cur = cur.parentElement;
    }}
    return null;
  }};
  el.appendChild = (child) => {{
    child.parentElement = el;
    el.children.push(child);
    if (!elements.includes(child)) elements.push(child);
    if (child._attrs && child._attrs.id) idMap.set(child._attrs.id, child);
    return child;
  }};
  el.querySelectorAll = (sel) => {{
    const out = [];
    const walk = (node) => {{
      for (const ch of node.children) {{
        if (matchesSelector(ch, sel)) out.push(ch);
        walk(ch);
      }}
    }};
    walk(el);
    return out;
  }};
  el.querySelector = (sel) => el.querySelectorAll(sel)[0] || null;
  return el;
}}

for (let i = 0; i < rawNodes.length; i++) {{
  const el = elements[i];
  const raw = rawNodes[i];
  attachDomMethods(el);
  if (raw.parent >= 0) {{
    el.parentElement = elements[raw.parent];
    elements[raw.parent].children.push(el);
  }}
  if (el._attrs.id) idMap.set(el._attrs.id, el);
}}

// Initialize <select> default value from first/selected <option>
for (const el of elements) {{
  syncSelectDefault(el);
}}

function createStubElement(tag) {{
  return attachDomMethods({{
    tagName: tag.toUpperCase(),
    _attrs: {{}},
    _text: '',
    _html: '',
    _listeners: {{}},
    children: [],
    parentElement: null,
    style: {{}},
    clientWidth: 600,
    width: 600,
    height: 240,
    _value: '',
    checked: false,
    disabled: false,
    files: [],
  }});
}}

const docRoot = elements[0];
const htmlEl = elements.find((e) => e.tagName === 'HTML')
  || createStubElement('html');
const bodyEl = elements.find((e) => e.tagName === 'BODY')
  || createStubElement('body');
bodyElRef = bodyEl;
activeEl = bodyEl;
const docListeners = {{}};
const documentShim = {{
  documentElement: htmlEl,
  body: bodyEl,
  get activeElement() {{ return activeEl || bodyEl; }},
  getElementById(id) {{ return idMap.get(id) || null; }},
  querySelectorAll(sel) {{ return docRoot.querySelectorAll(sel); }},
  querySelector(sel) {{ return docRoot.querySelector(sel); }},
  createElement: createStubElement,
  addEventListener(ev, fn) {{
    (docListeners[ev] = docListeners[ev] || []).push(fn);
  }},
  removeEventListener(ev, fn) {{
    if (!docListeners[ev]) return;
    docListeners[ev] = docListeners[ev].filter((f) => f !== fn);
  }},
  dispatchEvent(evt) {{
    const evObj = typeof evt === 'string' ? {{ type: evt }} : evt;
    (docListeners[evObj.type] || []).slice().forEach((fn) => fn(evObj));
  }},
}};

const store = new Map();
const localStorageShim = {{
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => {{ store.set(String(k), String(v)); }},
  removeItem: (k) => {{ store.delete(k); }},
}};

const winListeners = {{}};
const navObj = {{}};
if (mediaMode === 'denied') {{
  navObj.mediaDevices = {{
    async getUserMedia() {{
      const err = new Error('Permission denied');
      err.name = 'NotAllowedError';
      throw err;
    }}
  }};
}} else if (mediaMode === 'granted') {{
  navObj.mediaDevices = {{
    async getUserMedia() {{
      const track = {{
        kind: 'audio',
        stop() {{ trackStopCalls += 1; }}
      }};
      return {{ getTracks: () => [track], getAudioTracks: () => [track] }};
    }}
  }};
}}

class FakeAudioContext {{
  constructor() {{
    this.sampleRate = 16000;
    this.state = 'running';
    this.destination = {{}};
  }}
  async resume() {{ this.state = 'running'; }}
  async close() {{ this.state = 'closed'; }}
  createMediaStreamSource() {{
    return {{ connect() {{}}, disconnect() {{}} }};
  }}
  createBuffer(channels, length, sampleRate) {{
    const nCh = channels || 1;
    const nLen = length || 1;
    const chans = Array.from({{ length: nCh }}, () => new Float32Array(nLen));
    return {{
      sampleRate: sampleRate || this.sampleRate,
      length: nLen,
      numberOfChannels: chans.length,
      getChannelData: (idx) => chans[idx] || chans[0],
    }};
  }}
  createBufferSource() {{
    return {{
      buffer: null,
      onended: null,
      connect() {{}},
      disconnect() {{}},
      start() {{}},
      stop() {{}},
    }};
  }}
  createGain() {{
    return {{ gain: {{ value: 1 }}, connect() {{}}, disconnect() {{}} }};
  }}
  createAnalyser() {{
    return {{
      fftSize: 2048,
      frequencyBinCount: 1024,
      connect() {{}},
      disconnect() {{}},
      getFloatTimeDomainData(arr) {{ arr.fill(0.05); }},
    }};
  }}
  createScriptProcessor() {{
    return {{ connect() {{}}, disconnect() {{}}, onaudioprocess: null }};
  }}
  async decodeAudioData(buf) {{
    const n = 16000;
    const ch = new Float32Array(n);
    for (let i = 0; i < n; i++) {{
      ch[i] = 0.2 * Math.sin(2 * Math.PI * 440 * i / 16000);
    }}
    return {{
      sampleRate: 16000,
      length: n,
      numberOfChannels: 1,
      getChannelData: () => ch,
    }};
  }}
}}

class FakeFileReader {{
  readAsArrayBuffer(blob) {{
    Promise.resolve().then(() => {{
      this.result = blob && blob._buffer ? blob._buffer : new ArrayBuffer(44);
      if (this.onload) this.onload({{ target: this }});
    }});
  }}
}}

function FakeEvent(type) {{ this.type = type; }}
function FakeKeyboardEvent(type, init = {{}}) {{
  this.type = type;
  this.key = init.key || '';
  this.code = init.code || '';
  this.target = init.target || activeEl || bodyEl;
  this.defaultPrevented = false;
  this.preventDefault = () => {{ this.defaultPrevented = true; }};
}}

const sandbox = {{
  console: {{
    log() {{}},
    info() {{}},
    warn(...a) {{ warnings.push(a.map(String).join(' ')); }},
    error(...a) {{ errors.push(a.map(String).join(' ')); }},
  }},
  Date: class extends Date {{
    static now() {{ return clock.now(); }}
  }},
  performance: {{ now: () => clock.now() }},
  setTimeout: setTimeoutShim,
  clearTimeout: clearTimeoutShim,
  setInterval: setIntervalShim,
  clearInterval: clearIntervalShim,
  requestAnimationFrame: (cb) => setTimeoutShim(() => cb(clock.now()), 16),
  cancelAnimationFrame: clearTimeoutShim,
  document: documentShim,
  localStorage: localStorageShim,
  navigator: navObj,
  AudioContext: FakeAudioContext,
  webkitAudioContext: FakeAudioContext,
  FileReader: FakeFileReader,
  Event: FakeEvent,
  KeyboardEvent: FakeKeyboardEvent,
  DOMException: class extends Error {{
    constructor(msg, name) {{ super(msg); this.name = name || 'Error'; }}
  }},
  URLSearchParams,
  Math,
  ArrayBuffer,
  DataView,
  Uint8Array,
  Int16Array,
  Float32Array,
  Promise,
  getComputedStyle: () => ({{ getPropertyValue: () => '#9ca3af' }}),
  devicePixelRatio: 1,
  matchMedia: () => ({{ matches: false, addEventListener() {{}} }}),
  confirm: () => true,
  location: {{ hash: '', href: 'http://localhost/' }},
  history: {{ replaceState() {{}} }},
  name: '',
  addEventListener(ev, fn) {{
    (winListeners[ev] = winListeners[ev] || []).push(fn);
  }},
  removeEventListener(ev, fn) {{
    if (!winListeners[ev]) return;
    winListeners[ev] = winListeners[ev].filter((f) => f !== fn);
  }},
  dispatchEvent(evt) {{
    const evObj = typeof evt === 'string' ? {{ type: evt }} : evt;
    if (!evObj.target) evObj.target = sandbox;
    (winListeners[evObj.type] || []).slice().forEach((fn) => fn(evObj));
  }},
  __clock: clock,
  __trackStopCalls: () => trackStopCalls,
  __assert: assert,
}};
sandbox.window = sandbox;
sandbox.self = sandbox;
sandbox.globalThis = sandbox;

const ctx = vm.createContext(sandbox);
process.on('unhandledRejection', (err) => {{ uncaught.push(String(err)); }});
process.on('uncaughtException', (err) => {{ uncaught.push(String(err)); }});

let result = null;
(async () => {{
  try {{
    const pageVm = new vm.Script(pageScript, {{ filename: 'docs_index.js' }});
    pageVm.runInContext(ctx);
    const fn = new vm.Script(
      '(async () => {{ ' + {json.dumps(js_test_code)} + ' }})()',
      {{ filename: 'e2e_test.js' }}
    );
    result = await fn.runInContext(ctx);
    await new Promise((r) => setTimeout(r, 15));
  }} catch (err) {{
    uncaught.push(err && err.stack ? err.stack : String(err));
  }}
  process.stdout.write(JSON.stringify({{
    ok: errors.length === 0 && uncaught.length === 0,
    errors,
    warnings,
    uncaught,
    result,
  }}));
}})();
"""
    proc = subprocess.run(
        [NODE_BIN, "-e", runner_js],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Node exited {proc.returncode}: stderr={proc.stderr}"
    )
    payload = json.loads(proc.stdout)
    assert payload["uncaught"] == [], (
        f"Uncaught JS errors: {payload['uncaught']}"
    )
    assert payload["errors"] == [], f"console.error calls: {payload['errors']}"
    return payload


# ---------------------------------------------------------------------------
# Streamlit AppTest Discovery Helpers
# ---------------------------------------------------------------------------


def _run_snake_apptest():
    from streamlit.testing.v1 import AppTest

    app_path = REPO_ROOT / "apps" / "snake_app.py"
    assert app_path.is_file(), f"Missing deliverable Streamlit app: {app_path}"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception, f"Streamlit exception on boot: {at.exception}"
    return at


def _find_button(at: Any, *keywords: str):
    for btn in at.button:
        lbl = str(btn.label).lower()
        if any(kw.lower() in lbl for kw in keywords):
            return btn
    return None


def _find_choice_widget(at: Any, *option_keywords: str):
    for widget in [*at.selectbox, *at.radio]:
        opts = " ".join(str(o).lower() for o in widget.options)
        if any(kw.lower() in opts for kw in option_keywords):
            return widget
    return None


def _select_option_matching(widget: Any, *keywords: str) -> str:
    for opt in widget.options:
        if any(kw.lower() in str(opt).lower() for kw in keywords):
            widget.set_value(opt)
            return str(opt)
    raise AssertionError(
        f"No option matching {keywords} in {list(widget.options)}"
    )


def _all_rendered_text(at: Any) -> str:
    parts: list[str] = []
    for coll_name in (
        "title",
        "header",
        "subheader",
        "markdown",
        "text",
        "caption",
        "info",
        "warning",
        "error",
        "success",
        "code",
        "dataframe",
        "table",
        "json",
    ):
        for item in getattr(at, coll_name, []):
            parts.append(str(getattr(item, "value", "")))
    for metric in getattr(at, "metric", []):
        parts.append(f"{metric.label}:{metric.value}")
    return "\n".join(parts)


def _activate_clip_replay_mode(at: Any) -> Any:
    mode_w = _find_choice_widget(at, "clip", "replay", "wav")
    if mode_w is not None:
        _select_option_matching(mode_w, "clip", "replay", "wav")
        at.run()
        assert not at.exception
    assert len(at.file_uploader) >= 1, (
        "Missing st.file_uploader for Clip Replay"
    )
    snr_sliders = [
        sl
        for sl in at.slider
        if "snr" in str(sl.label).lower() or "db" in str(sl.label).lower()
    ]
    assert len(snr_sliders) >= 1, "Missing SNR slider for Clip Replay"
    return snr_sliders[0]


def _activate_live_mic_mode(at: Any) -> None:
    mic_w = _find_choice_widget(at, "mic", "live")
    if mic_w is not None:
        _select_option_matching(mic_w, "mic", "live")
        at.run()
        assert not at.exception
    assert len(at.audio_input) >= 1, "Missing st.audio_input for Live Mic"
    mic_text = _all_rendered_text(at).lower()
    assert any(
        k in mic_text
        for k in (
            "mic",
            "audio",
            "sounddevice",
            "record",
            "fallback",
            "browser",
        )
    ), "Missing Live Mic / fallback status text"


def _upload_wav_and_assert_changed(
    at: Any,
    widget: Any,
    filename: str,
    wav_bytes: bytes,
) -> None:
    before = _all_rendered_text(at)
    widget.upload(filename, wav_bytes, "audio/wav")
    at.run()
    assert not at.exception
    if _all_rendered_text(at) == before:
        trigger = _find_button(
            at, "predict", "classify", "replay", "process", "run"
        )
        if trigger is not None:
            trigger.click().run()
            assert not at.exception
    assert _all_rendered_text(at) != before, (
        f"Uploading {filename} produced no observable UI/telemetry change"
    )


# ---------------------------------------------------------------------------
# Signature-Resilient Python DI, Gate & Opaque SnakeGame Helpers
# ---------------------------------------------------------------------------


def _make_command_gate(
    gate_cls: type[Any],
    confidence_threshold: float = 0.65,
    cooldown_ms: float = 350.0,
) -> Any:
    params = inspect.signature(gate_cls).parameters
    kwargs: dict[str, Any] = {}
    for k in ("confidence_threshold", "threshold", "min_confidence"):
        if k in params:
            kwargs[k] = confidence_threshold
            break
    for k in ("cooldown_ms", "min_cooldown_ms", "debounce_ms"):
        if k in params:
            kwargs[k] = cooldown_ms
            break
    return gate_cls(**kwargs)


def _gate_allows(
    gate: Any,
    pred: Any,
    *,
    now_ms: float,
    waveform: np.ndarray | None = None,
) -> bool:
    for method_name in ("allow", "accept", "should_accept", "evaluate"):
        fn = getattr(gate, method_name, None)
        if callable(fn):
            break
    else:
        raise AssertionError(f"No allow/accept method on {type(gate)}")

    params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {}
    for k in ("now_ms", "timestamp_ms", "t_ms"):
        if k in params:
            kwargs[k] = now_ms
            break
    for k in ("waveform", "audio", "samples"):
        if k in params:
            if (
                waveform is None
                and params[k].default is inspect.Parameter.empty
            ):
                kwargs[k] = _make_tone_waveform("up")
            else:
                kwargs[k] = waveform
            break
    res = fn(pred, **kwargs)
    if isinstance(res, tuple):
        return bool(res[0])
    if hasattr(res, "allowed"):
        return bool(res.allowed)
    if hasattr(res, "accepted"):
        return bool(res.accepted)
    return bool(res)


def _make_callable_frontend(adapter_cls: type[Any], name: str, fn: Any) -> Any:
    params = inspect.signature(adapter_cls).parameters
    kwargs: dict[str, Any] = {}
    for k in ("name", "frontend_name"):
        if k in params:
            kwargs[k] = name
            break
    for k in ("fn", "func", "extractor", "callable_fn"):
        if k in params:
            kwargs[k] = fn
            break
    if len(kwargs) == 2 or len(kwargs) == len(params):
        return adapter_cls(**kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return adapter_cls(name, fn)
    return adapter_cls(name, fn)


def _make_torch_frontend(adapter_cls: type[Any], name: str, module: Any) -> Any:
    params = inspect.signature(adapter_cls).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return adapter_cls(module)
    kwargs: dict[str, Any] = {}
    for k in ("module", "frontend", "model", "torch_frontend"):
        if k in params:
            kwargs[k] = module
            break
    if "name" in params:
        kwargs["name"] = name
    elif "frontend_name" in params:
        kwargs["frontend_name"] = name
    if kwargs:
        return adapter_cls(**kwargs)
    return adapter_cls(module)


_GRID_DIRS: tuple[tuple[str, tuple[int, int]], ...] = (
    ("up", (0, -1)),
    ("down", (0, 1)),
    ("left", (-1, 0)),
    ("right", (1, 0)),
)


def _cur_dir(game: Any) -> tuple[int, int]:
    b = list(game.body)
    return (b[0][0] - b[1][0], b[0][1] - b[1][1])


def _bfs_next_cmd(
    game: Any,
    goal: tuple[int, int],
    *,
    avoid_food: bool = True,
    goal_dir: tuple[int, int] | None = None,
) -> str:
    start = (tuple(game.head), _cur_dir(game))
    body_set = set(list(game.body)[:-1])
    food = tuple(game.food)
    queue: deque[tuple[tuple[tuple[int, int], tuple[int, int]], str | None]] = (
        deque([(start, None)])
    )
    seen = {start}
    while queue:
        (pos, cur_d), first_cmd = queue.popleft()
        if pos == goal and (goal_dir is None or cur_d == goal_dir):
            return first_cmd or "right"
        for cmd, d in _GRID_DIRS:
            if d == (-cur_d[0], -cur_d[1]):
                continue
            nx, ny = pos[0] + d[0], pos[1] + d[1]
            if not (0 <= nx < game.width and 0 <= ny < game.height):
                continue
            if (nx, ny) in body_set:
                continue
            if avoid_food and (nx, ny) == food and (nx, ny) != goal:
                continue
            nxt = ((nx, ny), d)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, first_cmd or cmd))
    if avoid_food:
        return _bfs_next_cmd(game, goal, avoid_food=False, goal_dir=goal_dir)
    for cmd, d in _GRID_DIRS:
        if d == (-start[1][0], -start[1][1]):
            continue
        nx, ny = start[0][0] + d[0], start[0][1] + d[1]
        if (
            0 <= nx < game.width
            and 0 <= ny < game.height
            and (nx, ny) not in body_set
        ):
            return cmd
    raise AssertionError("No safe move available on SnakeGame board")


def _align_horizontal_right(game: Any) -> None:
    safe_y = 2 if game.food[1] not in (1, 2, 3) else 8
    target_x = max(4, len(list(game.body)))
    for _ in range(120):
        b = list(game.body)
        if (
            all(y == safe_y for _, y in b)
            and _cur_dir(game) == (1, 0)
            and len(b) <= game.head[0] <= game.width - 3
        ):
            return
        if (
            game.head[1] == safe_y
            and _cur_dir(game) == (1, 0)
            and target_x <= game.head[0] < game.width - 3
            and (game.head[0] + 1, safe_y) != tuple(game.food)
        ):
            cmd = "right"
        else:
            cmd = _bfs_next_cmd(
                game,
                (target_x, safe_y),
                avoid_food=True,
                goal_dir=(1, 0),
            )
        game.apply_command(cmd)
        game.step()
        assert not game.game_over
    raise AssertionError("Failed to align SnakeGame horizontally")


# ===========================================================================
# TIER 1: Foundation, Configs, Static HTML & Deliverable Smoke
# ===========================================================================


def test_tier1_f1_repo_hygiene_git_tracked_files() -> None:
    proc = subprocess.run(
        [GIT_BIN, "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = proc.stdout.splitlines()
    assert tracked, "git ls-files returned empty list."
    forbidden_ext = (".wav", ".npy", ".npz", ".joblib", ".pt", ".pth")
    forbidden_dir = ("data/", "runs/", "figures/")
    for rel in tracked:
        assert not rel.endswith(forbidden_ext), (
            f"Forbidden artifact tracked in git: {rel}"
        )
        assert not rel.startswith(forbidden_dir), (
            f"Forbidden directory tracked in git: {rel}"
        )


def test_tier1_f1_yaml_configs_and_constants() -> None:
    base = load_config(REPO_ROOT / "configs" / "base.yaml")
    gmm = load_config(REPO_ROOT / "configs" / "gmm_hmm.yaml")
    conf = load_config(REPO_ROOT / "configs" / "mel_conformer.yaml")
    ev = load_config(REPO_ROOT / "configs" / "eval_snr.yaml")

    assert base["audio"]["sample_rate"] == SAMPLE_RATE == 16_000
    assert base["audio"]["clip_samples"] == CLIP_SAMPLES == 16_000
    assert base["training"]["protocol"] == "35class"

    assert gmm["experiment"]["device"] == "cpu"
    assert gmm["model"]["type"] == "gmm_hmm"
    assert gmm["model"]["features"]["n_mfcc"] == 13
    assert gmm["model"]["hmm"]["word_states"] == 6
    assert gmm["model"]["hmm"]["silence_states"] == 3
    assert gmm["model"]["hmm"]["n_mix"] == 6

    assert conf["model"]["type"] == "conformer"
    assert conf["model"]["frontend"] == "log_mel"

    assert ev["eval"]["protocol"] == "35class"
    assert ev["eval"]["snr_levels_db"] == list(SNR_LEVELS_DB)
    assert ev["eval"]["domains"] == ["indomain", "ood"]

    assert len(CLASSES_35) == 35
    for cmd in (*SNAKE_COMMANDS, "tree", "three"):
        assert cmd in CLASSES_35


def test_tier1_f2_mps_conformer_forward_backward_smoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_mps()
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    device = torch.device("mps")
    x = torch.randn(4, CLIP_SAMPLES, device=device, dtype=torch.float32)

    for fe in (LogMelFrontend(), SincNetFrontend()):
        model = ConformerKWS(frontend=fe, num_classes=35).to(device)
        logits = model(x)
        assert logits.shape == (4, 35)
        loss = logits.pow(2).mean()
        assert torch.isfinite(loss)
        loss.backward()
        if isinstance(fe, SincNetFrontend):
            for p in fe.cutoff_parameters():
                assert p.grad is not None
                assert torch.isfinite(p.grad).all()
                assert float(p.grad.abs().sum()) > 0.0


def test_tier1_f2_mps_benchmark_json_schema() -> None:
    bench_path = _resolve_runs_root() / "mps_benchmark.json"
    if not bench_path.is_file():
        msg = f"Missing {bench_path}"
        if os.environ.get("SPEECH_KWS_REQUIRE_ARTIFACTS") == "1":
            pytest.fail(f"SPEECH_KWS_REQUIRE_ARTIFACTS=1: {msg}")
        pytest.skip(msg)

    payload = json.loads(bench_path.read_text(encoding="utf-8"))
    assert payload["backbone_params"] == 364019
    assert payload["sincnet_frontend_params"] == 160
    assert len(payload["tap_keys_verified"]) == 8
    for key in (
        "mel_conformer_fp32",
        "sincnet_conformer_fp32",
        "sincnet_conformer_fp16",
    ):
        entry = payload["benchmarks"][key]
        assert float(entry["median_step_ms"]) > 0.0
        assert float(entry["est_epoch_sec"]) > 0.0
    assert isinstance(payload["recommendation"], str)


def _make_tiny_gmm_hmm(gmm_cls: type[Any]) -> Any:
    """Instantiate GMMHMMCWS defensively for fast synthetic tests."""
    desired: dict[str, Any] = {
        "n_mix": 1,
        "word_states": 3,
        "silence_states": 2,
        "n_iter": 2,
        "num_workers": 1,
    }
    params = inspect.signature(gmm_cls.__init__).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return gmm_cls(**desired)
    filtered = {k: v for k, v in desired.items() if k in params}
    if "n_states" in params and "word_states" not in params:
        filtered["n_states"] = 3
    return gmm_cls(**filtered)


def _fit_gmm_hmm_synthetic(model: Any) -> np.ndarray:
    """Fit GMMHMMCWS across all 35 classes using its public fit signature."""
    by_word: dict[str, np.ndarray] = {}
    waves: list[np.ndarray] = []
    labels: list[int] = []
    for idx, word in enumerate(CLASSES_35):
        pair = np.stack(
            [_make_tone_waveform(word, seed_offset=off) for off in range(2)],
            axis=0,
        )
        by_word[word] = pair
        waves.extend(pair)
        labels.extend([idx, idx])
    params = list(inspect.signature(model.fit).parameters)
    if "word_waveforms" in params:
        model.fit(by_word)
    else:
        model.fit(np.stack(waves, axis=0), np.asarray(labels, dtype=np.int64))
    return np.stack(waves, axis=0)


def test_tier1_f3_gmm_hmm_adapter_smoke() -> None:
    from speech_kws.models.gmm_hmm import GMMHMMCWS

    model = _make_tiny_gmm_hmm(GMMHMMCWS)
    x = _fit_gmm_hmm_synthetic(model)
    assert hasattr(model, "name") and hasattr(model, "protocol")
    logits = model.predict_logits(x[:4])
    assert logits.shape == (4, 35)
    assert logits.dtype == np.float32
    assert np.all(np.isfinite(logits))


def test_tier1_f4_spec_augment_smoke() -> None:
    from speech_kws.models.spec_augment import SpecAugment2D

    aug = SpecAugment2D()
    x = torch.randn(4, 101, 80, dtype=torch.float32)

    aug.train()
    y_train = aug(x)
    assert y_train.shape == x.shape
    assert torch.isfinite(y_train).all()

    aug.eval()
    y_eval = aug(x)
    assert y_eval.shape == x.shape
    assert torch.allclose(y_eval, x)


def test_tier1_f6_f7_snake_core_and_di_smoke() -> None:
    from speech_kws.demo import (
        CommandGate,
        CommandPrediction,
        DeterministicCommandPredictor,
        SnakeGame,
    )

    game = SnakeGame()
    assert game.width == 22
    assert game.height == 12
    assert game.score == 0
    assert not game.game_over
    fx, fy = game.food
    assert 0 <= fx < 22 and 0 <= fy < 12
    assert game.food not in game.body

    predictor = DeterministicCommandPredictor()
    gate = _make_command_gate(CommandGate)
    assert predictor.predict("go").command == "go"
    pred = predictor.predict("up")
    assert isinstance(pred, CommandPrediction)
    assert _gate_allows(gate, pred, now_ms=1000.0)

    game.apply_command("go")
    start_head = game.head
    game.step()
    assert game.head == (start_head[0] + 1, start_head[1])

    for cmd, expected_delta in (
        ("up", (0, -1)),
        ("left", (-1, 0)),
        ("down", (0, 1)),
        ("right", (1, 0)),
    ):
        game.apply_command(cmd)
        prev = game.head
        game.step()
        assert game.head == (
            prev[0] + expected_delta[0],
            prev[1] + expected_delta[1],
        )

    game.apply_command("stop")
    frozen = game.head
    game.step()
    assert game.head == frozen


def test_tier1_f8_streamlit_cold_boot_and_buttons() -> None:
    at = _run_snake_apptest()
    assert _find_button(at, "go", "play") is not None, (
        "Missing 'go'/'play' button in snake_app.py"
    )
    assert _find_button(at, "up") is not None, (
        "Missing 'up' button in snake_app.py"
    )
    assert _find_button(at, "stop", "pause") is not None, (
        "Missing 'stop'/'pause' button in snake_app.py"
    )
    assert _find_button(at, "reset") is not None, (
        "Missing 'reset' button in snake_app.py"
    )

    prev_text = _all_rendered_text(at)
    for kws in (("go", "play"), ("up",), ("stop", "pause"), ("reset",)):
        btn = _find_button(at, *kws)
        assert btn is not None, f"Missing button for {kws}"
        btn.click().run()
        assert not at.exception, f"Button {btn.label!r} raised {at.exception}"
        cur_text = _all_rendered_text(at)
        assert cur_text != prev_text, (
            f"Button {btn.label!r} produced no observable UI state change"
        )
        prev_text = cur_text


def test_tier1_f9_web_html_integrity_and_clean_boot() -> None:
    parsed = _parse_docs_index()
    assert len(parsed.all_ids) == len(set(parsed.all_ids)), (
        "Duplicate HTML id attributes found in docs/index.html"
    )
    id_set = set(parsed.all_ids)
    for req_id in (
        "tab-demo",
        "panel-demo",
        "canvas-snake",
        "snake-model",
        "snake-toggle",
        "snake-reset",
        "snake-score",
        "snake-status",
        "snake-cmd-log",
    ):
        assert req_id in id_set, f"Missing required HTML id #{req_id}"

    cmd_dirs = {
        n["attrs"].get("data-dir")
        for n in parsed.nodes
        if "snake-cmd" in n["attrs"].get("class", "").split()
    }
    assert cmd_dirs >= set(SNAKE_COMMANDS)

    script_text = "\n".join(parsed.scripts)
    assert not re.search(r"(?:^|[;\n{(])\s*var\s+[A-Za-z_${\[]", script_text), (
        "Avoid var declarations in docs/index.html"
    )

    out = _run_node_web_harness(
        "document.getElementById('tab-demo').click(); return { ok: true };"
    )
    assert out["ok"] is True


def test_tier1_f9_web_speech_snake_di_api_surface() -> None:
    js = """
    document.getElementById('tab-demo').click();
    const di = window.SpeechSnakeDI;
    __assert.ok(di, 'window.SpeechSnakeDI must be defined');
    for (const fn of [
      'registerFrontend', 'registerModel', 'setFrontend',
      'setModel', 'getState', 'dispatchInput'
    ]) {
      __assert.strictEqual(
        typeof di[fn], 'function', 'Missing DI method ' + fn
      );
    }
    return di.getState();
    """
    out = _run_node_web_harness(js)
    assert out["result"] is not None


# ===========================================================================
# TIER 2: Boundary Value Analysis & Negative Inputs
# ===========================================================================


def test_tier2_f3_f5_gmm_hmm_numeric_safety_float16() -> None:
    from speech_kws.models.gmm_hmm import GMMHMMCWS

    model = _make_tiny_gmm_hmm(GMMHMMCWS)
    _fit_gmm_hmm_synthetic(model)

    extreme = np.stack(
        [
            np.zeros(CLIP_SAMPLES, dtype=np.float32),
            np.full(CLIP_SAMPLES, 1e-7, dtype=np.float32),
            np.ones(CLIP_SAMPLES, dtype=np.float32),
            -np.ones(CLIP_SAMPLES, dtype=np.float32),
        ],
        axis=0,
    )
    logits = model.predict_logits(extreme)
    assert logits.shape == (4, 35)
    assert logits.dtype == np.float32
    assert np.all(np.isfinite(logits))
    assert np.all(np.max(logits, axis=1) <= 1e-5), (
        "Expected row-max shifted log-likelihoods <= 0 for float16 safety"
    )
    f16 = logits.astype(np.float16)
    assert np.all(np.isfinite(f16))


def test_tier2_f6_snake_reversal_collision_and_vacated_tail() -> None:
    from speech_kws.demo import SnakeGame

    # 180-degree reversal guard in all 4 directions
    for cur_cmd, opposite_cmd, delta in (
        ("up", "down", (0, -1)),
        ("left", "right", (-1, 0)),
        ("down", "up", (0, 1)),
        ("right", "left", (1, 0)),
    ):
        g = SnakeGame()
        g.apply_command("go")
        if cur_cmd == "left":
            g.apply_command("up")
            g.step()
            g.apply_command("left")
            g.step()
        elif cur_cmd != "right":
            g.apply_command(cur_cmd)
            g.step()
        g.apply_command(opposite_cmd)
        before = g.head
        g.step()
        assert not g.game_over
        assert g.head == (before[0] + delta[0], before[1] + delta[1])

    # Vacated-tail move on a 2x2 loop (length 4) must NOT self-collide
    loop_game: Any = None
    for _ in range(3):
        cand = SnakeGame()
        cand.apply_command("go")
        for _ in range(120):
            if len(list(cand.body)) >= 4:
                break
            cand.apply_command(
                _bfs_next_cmd(cand, tuple(cand.food), avoid_food=False)
            )
            cand.step()
            assert not cand.game_over
        _align_horizontal_right(cand)
        if len(list(cand.body)) == 4:
            loop_game = cand
            break
    assert loop_game is not None and len(list(loop_game.body)) == 4

    loop_game.apply_command("down")
    loop_game.step()
    loop_game.apply_command("left")
    loop_game.step()
    tail_tip = list(loop_game.body)[-1]
    loop_game.apply_command("up")
    loop_game.step()
    assert not loop_game.game_over
    assert loop_game.head == tail_tip

    # Non-tail body collision (length >= 5) triggers game_over
    for _ in range(120):
        if len(list(loop_game.body)) >= 5:
            break
        loop_game.apply_command(
            _bfs_next_cmd(loop_game, tuple(loop_game.food), avoid_food=False)
        )
        loop_game.step()
        assert not loop_game.game_over
    assert len(list(loop_game.body)) >= 5
    _align_horizontal_right(loop_game)
    loop_game.apply_command("down")
    loop_game.step()
    loop_game.apply_command("left")
    loop_game.step()
    loop_game.apply_command("up")
    loop_game.step()
    assert loop_game.game_over

    # All 4 wall collisions trigger game_over via public API
    wall_setups = (
        ("right", (), lambda w, _h: (w - 1, None)),
        ("left", ("turn_away",), lambda _w, _h: (0, None)),
        ("up", (), lambda _w, _h: (None, 0)),
        ("down", (), lambda _w, h: (None, h - 1)),
    )
    for wall_cmd, setup, expected_edge in wall_setups:
        wg = SnakeGame()
        wg.apply_command("go")
        if setup:
            wg.apply_command("down" if wg.head[1] <= 1 else "up")
            wg.step()
        wg.apply_command(wall_cmd)
        prev_head = wg.head
        for _ in range(max(wg.width, wg.height) + 2):
            if wg.game_over:
                break
            prev_head = wg.head
            wg.step()
        assert wg.game_over, f"Expected {wall_cmd} wall collision game_over"
        exp_x, exp_y = expected_edge(wg.width, wg.height)
        if exp_x is not None:
            assert prev_head[0] == exp_x
        if exp_y is not None:
            assert prev_head[1] == exp_y


def test_tier2_f6_command_gate_bva() -> None:
    from speech_kws.demo import CommandGate, CommandPrediction

    gate = _make_command_gate(
        CommandGate, confidence_threshold=0.65, cooldown_ms=350.0
    )
    loud_wav = _make_tone_waveform("up")
    silent_wav = np.zeros(CLIP_SAMPLES, dtype=np.float32)

    def _pred(cmd: str | None, conf: float, raw: str = "up") -> Any:
        return CommandPrediction(
            command=cmd,
            raw_label=raw,
            confidence=conf,
            probs={raw: conf},
            latency_ms=2.0,
            frontend_features=None,
            model_name="stub",
            frontend_name="stub_fe",
            reason="ok",
        )

    assert not _gate_allows(
        gate, _pred("up", 0.65), now_ms=1000.0, waveform=loud_wav
    )
    assert not _gate_allows(
        gate, _pred("up", 0.99), now_ms=1000.0, waveform=silent_wav
    )
    for distractor in ("tree", "yes", "unknown"):
        assert not _gate_allows(
            gate,
            _pred(None, 0.99, raw=distractor),
            now_ms=1000.0,
            waveform=loud_wav,
        )

    assert _gate_allows(
        gate, _pred("up", 0.66), now_ms=1000.0, waveform=loud_wav
    )
    assert not _gate_allows(
        gate, _pred("left", 0.95), now_ms=1349.0, waveform=loud_wav
    )
    assert _gate_allows(
        gate, _pred("left", 0.95), now_ms=1350.0, waveform=loud_wav
    )


def test_tier2_f7_di_swapping_frontends_predictors_and_custom_provider() -> (
    None
):
    from speech_kws.demo import (
        CallableFrontendAdapter,
        ComposedFrontendModelPredictor,
        ConformerKWSPredictor,
        DeterministicCommandPredictor,
        EnergyTemplateKeywordPredictor,
        KWSAdapterPredictor,
        SnakeGame,
        TorchFrontendAdapter,
    )
    from speech_kws.models.gmm_hmm import GMMHMMCWS

    # 1) Swap 4+ distinct front-ends on loud & silent waveforms
    frontends = [
        (
            _make_torch_frontend(
                TorchFrontendAdapter, "log_mel", LogMelFrontend()
            ),
            (101, 80),
        ),
        (
            _make_torch_frontend(
                TorchFrontendAdapter, "sincnet", SincNetFrontend()
            ),
            (101, 80),
        ),
        (
            _make_callable_frontend(
                CallableFrontendAdapter, "mfcc_39", extract_mfcc_39
            ),
            (101, 39),
        ),
        (
            _make_callable_frontend(
                CallableFrontendAdapter, "lpcc_16", extract_lpcc
            ),
            (101, 16),
        ),
        (
            _make_callable_frontend(
                CallableFrontendAdapter, "plp_13", extract_plp
            ),
            (101, 13),
        ),
        (
            _make_callable_frontend(
                CallableFrontendAdapter, "log_mel_np", extract_log_mel
            ),
            (101, 80),
        ),
    ]
    loud = _make_tone_waveform("go")
    silent = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    for fe, expected_shape in frontends:
        for wav in (loud, silent):
            feats = fe.extract(wav)
            assert feats.shape == expected_shape
            assert feats.dtype == np.float32
            assert np.all(np.isfinite(feats))

    # 2) Swap custom opaque user-defined AcousticFrontend + FeatureClassifier
    class CustomOpaqueFrontend:
        name = "custom_band_energy"
        sample_rate = SAMPLE_RATE

        def extract(self, waveform: np.ndarray) -> np.ndarray:
            arr = np.asarray(waveform, dtype=np.float32).reshape(100, -1)
            return arr[:, :8].astype(np.float32)

    class CustomOpaqueClassifier:
        name = "custom_rule_cls"
        class_names = CLASSES_35

        def predict_logits_from_features(
            self, features: np.ndarray
        ) -> np.ndarray:
            logits = np.full(len(CLASSES_35), -5.0, dtype=np.float32)
            energy = float(np.mean(np.square(features)))
            target = "go" if energy > 1e-4 else "stop"
            logits[CLASSES_35.index(target)] = 5.0
            return logits

    custom_predictor = ComposedFrontendModelPredictor(
        frontend=CustomOpaqueFrontend(),
        classifier=CustomOpaqueClassifier(),
    )

    gmm = _make_tiny_gmm_hmm(GMMHMMCWS)
    _fit_gmm_hmm_synthetic(gmm)

    predictors = [
        DeterministicCommandPredictor(),
        EnergyTemplateKeywordPredictor(),
        ConformerKWSPredictor(
            ConformerKWS(LogMelFrontend(), num_classes=35),
            class_names=CLASSES_35,
        ),
        KWSAdapterPredictor(gmm, class_names=CLASSES_35),
        custom_predictor,
    ]
    for pred_impl in predictors:
        res = pred_impl.predict(loud, sample_rate=SAMPLE_RATE)
        assert res.latency_ms >= 0.0
        assert 0.0 <= res.confidence <= 1.0
        assert isinstance(res.probs, dict)

    # Custom predictor drives SnakeGame cleanly
    game = SnakeGame()
    out_go = custom_predictor.predict(loud)
    assert out_go.command == "go"
    game.apply_command(out_go.command)
    before = game.head
    game.step()
    assert game.head == (before[0] + 1, before[1])


def test_tier2_f8_streamlit_boundary_and_mic_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    at = _run_snake_apptest()
    silent_bytes = _make_wav_bytes(np.zeros(CLIP_SAMPLES, dtype=np.float32))

    # Clip Replay mode must exist and degrade cleanly on silent WAV
    _activate_clip_replay_mode(at)
    at.file_uploader[0].upload("silence.wav", silent_bytes, "audio/wav")
    at.run()
    assert not at.exception

    # Live Mic mode must exist with sounddevice-absent status/fallback
    _activate_live_mic_mode(at)
    at.audio_input[0].upload("mic_silence.wav", silent_bytes, "audio/wav")
    at.run()
    assert not at.exception


def test_tier2_f9_web_gate_keyboard_guards_and_mic_errors() -> None:
    js_gate_and_keys = """
    const di = window.SpeechSnakeDI;
    __assert.ok(di, 'Missing window.SpeechSnakeDI');

    // Guard 1: Keys while demo panel is hidden should not start Snake
    const panelDemo = document.getElementById('panel-demo');
    __assert.ok(panelDemo.classList.contains('hidden'));
    const hiddenEvt = new KeyboardEvent(
      'keydown', { key: ' ', target: document.body }
    );
    window.dispatchEvent(hiddenEvt);
    __clock.advance(50);
    __assert.strictEqual(
      document.getElementById('snake-status').textContent, 'Paused'
    );

    // Activate demo panel
    document.getElementById('tab-demo').click();

    // Inject gate-probe frontend (real RMS) and model (inspects input)
    let nextConf = 0.50;
    let nextCmd = 'up';
    di.registerFrontend({
      id: 'gate_fe',
      name: 'GateFE',
      nBins: 8,
      extract(samples) {
        let sumSq = 0;
        for (let i = 0; i < samples.length; i++) {
          sumSq += samples[i] * samples[i];
        }
        const rms = samples.length ? Math.sqrt(sumSq / samples.length) : 0;
        return {
          frames: 10,
          bins: 8,
          data: new Float32Array(80),
          summary: { rms, zcr: 0.1, highBandRatio: 0.3 },
        };
      },
    });
    di.registerModel({
      id: 'gate_model',
      name: 'GateModel',
      defaultFrontendId: 'gate_fe',
      latencyMs: 0,
      predict(input) {
        const isCmdObj = input && typeof input === 'object'
          && !(input instanceof Float32Array)
          && typeof input.command === 'string';
        const cmd = typeof input === 'string'
          ? input
          : (isCmdObj ? input.command : nextCmd);
        const conf = (typeof input === 'string' || isCmdObj) ? 0.99 : nextConf;
        return {
          command: cmd,
          rawLabel: cmd,
          confidence: conf,
          probs: { [cmd]: conf },
          latencyMs: 0,
          misfired: false,
          reason: 'test',
        };
      },
    });
    di.setFrontend('gate_fe');
    di.setModel('gate_model');

    const stEl = document.getElementById('snake-status');
    const resetEl = document.getElementById('snake-reset');
    const audioSample = new Float32Array(16000).fill(0.1);
    const silenceSample = new Float32Array(16000);

    // Guard 2: Keys targeting focused <select> or <input> while RUNNING
    di.dispatchInput({ type: 'command', command: 'go' });
    __clock.advance(50);
    __assert.strictEqual(stEl.textContent, 'Running');
    const sel = document.getElementById('snake-model');
    sel.focus();
    const selEvt = new KeyboardEvent('keydown', { key: 'w', target: sel });
    window.dispatchEvent(selEvt);
    __assert.strictEqual(selEvt.defaultPrevented, false);

    const inp = document.createElement('input');
    document.body.appendChild(inp);
    inp.focus();
    const inpEvt = new KeyboardEvent('keydown', { key: 's', target: inp });
    window.dispatchEvent(inpEvt);
    __assert.strictEqual(inpEvt.defaultPrevented, false);
    document.body.focus();

    // Reset & test exact confidence threshold boundary: 0.50 / 0.65 vs 0.66
    resetEl.click();
    __clock.advance(500);
    __assert.strictEqual(stEl.textContent, 'Paused');

    nextConf = 0.50;
    nextCmd = 'go';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(200);
    __assert.strictEqual(stEl.textContent, 'Paused');

    nextConf = 0.65;
    nextCmd = 'go';
    __clock.advance(500);
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(200);
    __assert.strictEqual(stEl.textContent, 'Paused');

    nextConf = 0.66;
    nextCmd = 'go';
    __clock.advance(500);
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(200);
    __assert.strictEqual(stEl.textContent, 'Running');

    nextConf = 0.65;
    nextCmd = 'stop';
    __clock.advance(500);
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(200);
    __assert.strictEqual(stEl.textContent, 'Running');

    nextConf = 0.66;
    nextCmd = 'stop';
    __clock.advance(500);
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(200);
    __assert.strictEqual(stEl.textContent, 'Paused');

    // Silence VAD: zero-RMS buffer must be rejected even at confidence 0.99
    __clock.advance(500);
    nextConf = 0.99;
    nextCmd = 'go';
    di.dispatchInput({
      type: 'audio', samples: silenceSample, sampleRate: 16000
    });
    __clock.advance(200);
    __assert.strictEqual(stEl.textContent, 'Paused');

    // Distractor "tree" must be rejected and NOT consume 350 ms cooldown
    __clock.advance(500);
    nextConf = 0.99;
    nextCmd = 'tree';
    const rTree = di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(200);
    __assert.strictEqual(stEl.textContent, 'Paused');
    if (rTree && typeof rTree === 'object' && 'accepted' in rTree) {
      __assert.strictEqual(rTree.accepted, false);
    }

    __clock.advance(500);
    nextCmd = 'go';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(500);
    __assert.strictEqual(stEl.textContent, 'Running');
    nextCmd = 'tree';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(100);
    nextCmd = 'stop';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(100);
    __assert.strictEqual(stEl.textContent, 'Paused');

    // 350 ms cooldown: +200 ms blocked BEFORE +400 ms accepted
    __clock.advance(500);
    nextConf = 0.92;
    nextCmd = 'go';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(50);
    __assert.strictEqual(stEl.textContent, 'Running');

    __clock.advance(150); // 200 ms elapsed -> blocked
    nextCmd = 'stop';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(50);
    __assert.strictEqual(stEl.textContent, 'Running');

    __clock.advance(400); // > 350 ms -> accepted
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(50);
    __assert.strictEqual(stEl.textContent, 'Paused');

    // Directional command ('up') also sets 350 ms global cooldown
    __clock.advance(500);
    nextCmd = 'go';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(500);
    nextCmd = 'up';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(200);
    nextCmd = 'stop';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(50);
    __assert.strictEqual(stEl.textContent, 'Running');
    __clock.advance(400);
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(50);
    __assert.strictEqual(stEl.textContent, 'Paused');

    // 180-degree reversal guard (right -> left, up -> down)
    resetEl.click();
    __clock.advance(500);
    nextCmd = 'go';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(50);
    __assert.strictEqual(stEl.textContent, 'Running');

    __clock.advance(500);
    nextCmd = 'left';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(500);
    __assert.strictEqual(stEl.textContent, 'Running');

    __clock.advance(500);
    nextCmd = 'up';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(450);
    nextCmd = 'down';
    di.dispatchInput({
      type: 'audio', samples: audioSample, sampleRate: 16000
    });
    __clock.advance(500);
    __assert.strictEqual(stEl.textContent, 'Running');

    return { ok: true };
    """
    _run_node_web_harness(js_gate_and_keys, media_mode="denied")

    # Verify required micBtn + mediaDevices missing/NotAllowedError fallback
    js_mic_trigger = """
    document.getElementById('tab-demo').click();
    const panelDemo = document.getElementById('panel-demo');
    const btns = Array.from(panelDemo.querySelectorAll('button'));
    const micBtn = btns.find(
      (b) => b.getAttribute('role') !== 'tab'
        && /mic|microphone|live/i.test(b.textContent || b.id)
    );
    __assert.ok(micBtn, 'Missing Live Mic button in #panel-demo');
    micBtn.click();
    await Promise.resolve();
    await Promise.resolve();
    return { clickedMic: true };
    """
    res_missing = _run_node_web_harness(js_mic_trigger, media_mode="missing")
    assert res_missing["result"]["clickedMic"] is True
    res_denied = _run_node_web_harness(js_mic_trigger, media_mode="denied")
    assert res_denied["result"]["clickedMic"] is True


# ===========================================================================
# TIER 3: Cross-Feature Pairwise Integration
# ===========================================================================


def test_tier3_f3_f5_gmm_hmm_train_to_eval_snr_cli(tmp_path: Path) -> None:
    _build_synthetic_micro_corpus(tmp_path)
    gmm_cfg = _write_tmp_config(
        REPO_ROOT / "configs" / "gmm_hmm.yaml",
        tmp_path / "configs" / "gmm_hmm_tiny.yaml",
        tmp_path,
        updates={
            "model": {
                "hmm": {
                    "word_states": 3,
                    "silence_states": 2,
                    "n_mix": 1,
                    "n_iter": 2,
                    "num_workers": 1,
                }
            }
        },
    )
    eval_cfg = _write_tmp_config(
        REPO_ROOT / "configs" / "eval_snr.yaml",
        tmp_path / "configs" / "eval_snr_tiny.yaml",
        tmp_path,
        updates={
            "eval": {"batch_size": 16, "latency_warmup": 1, "latency_trials": 3}
        },
    )

    train_proc = _run_cli(
        "scripts/train_gmm_hmm.py",
        ["--config", str(gmm_cfg)],
        cwd=tmp_path,
        tmp_root=tmp_path,
    )
    assert train_proc.returncode == 0, (
        f"train_gmm_hmm failed:\n{train_proc.stdout}\n{train_proc.stderr}"
    )

    run_dirs = sorted((tmp_path / "runs").glob("gmm_hmm*"))
    assert run_dirs, "No gmm_hmm run directory created"
    ckpt = _find_checkpoint_in_run(
        run_dirs[-1], prefer=("gmm_hmm.joblib", "model.joblib", "best.joblib")
    )

    eval_out = tmp_path / "eval_gmm_out"
    eval_proc = _run_cli(
        "scripts/eval_snr.py",
        [
            "--model-type",
            "gmm_hmm",
            "--checkpoint",
            str(ckpt),
            "--eval-config",
            str(eval_cfg),
            "--output-dir",
            str(eval_out),
        ],
        cwd=tmp_path,
        tmp_root=tmp_path,
    )
    assert eval_proc.returncode == 0, (
        f"eval_snr (gmm_hmm) failed:\n{eval_proc.stdout}\n{eval_proc.stderr}"
    )
    _assert_eval_outputs_schema(eval_out, expected_num_samples=35)


def test_tier3_f4_f5_conformer_train_to_eval_snr_cli(tmp_path: Path) -> None:
    _build_synthetic_micro_corpus(tmp_path)
    conf_cfg = _write_tmp_config(
        REPO_ROOT / "configs" / "mel_conformer.yaml",
        tmp_path / "configs" / "mel_conformer_tiny.yaml",
        tmp_path,
        updates={
            "experiment": {"device": "cpu"},
            "training": {"epochs": 1, "batch_size": 16, "warmup_epochs": 1},
        },
    )
    eval_cfg = _write_tmp_config(
        REPO_ROOT / "configs" / "eval_snr.yaml",
        tmp_path / "configs" / "eval_snr_tiny.yaml",
        tmp_path,
        updates={
            "eval": {"batch_size": 16, "latency_warmup": 1, "latency_trials": 3}
        },
    )

    train_proc = _run_cli(
        "scripts/train_conformer.py",
        ["--config", str(conf_cfg)],
        cwd=tmp_path,
        tmp_root=tmp_path,
    )
    assert train_proc.returncode == 0, (
        f"train_conformer failed:\n{train_proc.stdout}\n{train_proc.stderr}"
    )

    run_dirs = sorted((tmp_path / "runs").glob("mel_conformer*"))
    assert run_dirs, "No mel_conformer run directory created"
    run_dir = run_dirs[-1]
    for expected_file in (
        run_dir / "checkpoints" / "best.pt",
        run_dir / "checkpoints" / "last.pt",
        run_dir / "metrics.jsonl",
        run_dir / "train_summary.json",
        run_dir / "config.yaml",
        run_dir / "env_snapshot.json",
    ):
        assert expected_file.is_file(), f"Missing {expected_file}"

    eval_out = tmp_path / "eval_conf_out"
    eval_proc = _run_cli(
        "scripts/eval_snr.py",
        [
            "--model-type",
            "conformer",
            "--checkpoint",
            str(run_dir / "checkpoints" / "best.pt"),
            "--eval-config",
            str(eval_cfg),
            "--output-dir",
            str(eval_out),
        ],
        cwd=tmp_path,
        tmp_root=tmp_path,
    )
    assert eval_proc.returncode == 0, (
        f"eval_snr (conformer) failed:\n{eval_proc.stdout}\n{eval_proc.stderr}"
    )
    _assert_eval_outputs_schema(eval_out, expected_num_samples=35)


def test_tier3_f6_f7_pairwise_frontend_predictor_snake_matrix() -> None:
    from speech_kws.demo import (
        CallableFrontendAdapter,
        ComposedFrontendModelPredictor,
        ConformerKWSPredictor,
        DeterministicCommandPredictor,
        SnakeGame,
        TorchFrontendAdapter,
    )

    class SequenceFeatureClassifier:
        def __init__(self, label: str) -> None:
            self.name = f"seq_{label}"
            self.class_names = CLASSES_35
            self._target = label

        def predict_logits_from_features(
            self, features: np.ndarray
        ) -> np.ndarray:
            assert features.ndim == 2 and np.all(np.isfinite(features))
            out = np.full(len(CLASSES_35), -4.0, dtype=np.float32)
            out[CLASSES_35.index(self._target)] = 6.0
            return out

    fe_pairs = [
        _make_torch_frontend(TorchFrontendAdapter, "log_mel", LogMelFrontend()),
        _make_torch_frontend(
            TorchFrontendAdapter, "sincnet", SincNetFrontend()
        ),
        _make_callable_frontend(
            CallableFrontendAdapter, "mfcc_39", extract_mfcc_39
        ),
    ]
    wav = _make_tone_waveform("up")
    for fe in fe_pairs:
        composed = ComposedFrontendModelPredictor(
            frontend=fe, classifier=SequenceFeatureClassifier("up")
        )
        pred = composed.predict(wav)
        assert pred.command == "up"
        if pred.frontend_features is not None:
            assert pred.frontend_features.ndim == 2
            assert np.all(np.isfinite(pred.frontend_features))

        g = SnakeGame()
        g.apply_command("go")
        g.apply_command(pred.command)
        start = g.head
        g.step()
        assert g.head == (start[0], start[1] - 1)

    for conf_model in (
        ConformerKWS(LogMelFrontend(), num_classes=35),
        ConformerKWS(SincNetFrontend(), num_classes=35),
    ):
        cp = ConformerKWSPredictor(conf_model, class_names=CLASSES_35)
        res = cp.predict(wav)
        assert isinstance(res.latency_ms, float) and res.latency_ms >= 0.0
        assert 0.0 <= res.confidence <= 1.0
        if res.frontend_features is not None:
            assert res.frontend_features.shape == (101, 80)

    det = DeterministicCommandPredictor()
    assert det.predict("go").command == "go"


def test_tier3_f8_streamlit_pairwise_di_clip_snr_and_mic_upload() -> None:
    at = _run_snake_apptest()

    fe_sel = _find_choice_widget(at, "log-mel", "log_mel", "sincnet", "mfcc")
    model_sel = _find_choice_widget(
        at, "deterministic", "conformer", "template", "gmm"
    )
    assert fe_sel is not None, "Missing DI front-end selector in snake_app.py"
    assert model_sel is not None, "Missing DI model selector in snake_app.py"
    assert len(fe_sel.options) >= 2, (
        "Expected >= 2 front-end options in snake_app.py"
    )
    assert len(model_sel.options) >= 2, (
        "Expected >= 2 model options in snake_app.py"
    )

    for opt in fe_sel.options[:2]:
        fe_sel.set_value(opt)
        at.run()
        assert not at.exception

    for opt in model_sel.options[:2]:
        model_sel.set_value(opt)
        at.run()
        assert not at.exception

    snr_slider = _activate_clip_replay_mode(at)
    snr_slider.set_value(0)
    at.run()
    assert not at.exception

    wav_up = _make_wav_bytes(_make_tone_waveform("up"))
    _upload_wav_and_assert_changed(
        at, at.file_uploader[0], "up_clip.wav", wav_up
    )

    _activate_live_mic_mode(at)
    _upload_wav_and_assert_changed(at, at.audio_input[0], "mic_go.wav", wav_up)


def test_tier3_f9_web_pairwise_di_frontends_keyboard_and_clip_snr() -> None:
    js = """
    document.getElementById('tab-demo').click();
    const di = window.SpeechSnakeDI;
    __assert.ok(di, 'Missing window.SpeechSnakeDI');

    const state0 = di.getState();
    const rawFe = state0.frontends
      || state0.registeredFrontends
      || state0.frontendIds
      || [];
    const feList = Array.isArray(rawFe) ? rawFe : Object.values(rawFe);
    __assert.ok(feList.length >= 2, 'Expected >= 2 registered JS front-ends');

    const buf = new Float32Array(16000);
    for (let i = 0; i < buf.length; i++) {
      buf[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / 16000);
    }

    // Exercise every registered built-in front-end via setFrontend + spy model
    const seenFrontends = new Set();
    let activeFeId = '';
    di.registerModel({
      id: 'fe_spy_model',
      name: 'FrontendSpyModel',
      defaultFrontendId: typeof feList[0] === 'string'
        ? feList[0]
        : feList[0].id,
      latencyMs: 0,
      predict(input, frontend) {
        __assert.ok(
          frontend && typeof frontend.extract === 'function',
          'Model predict() did not receive FrontEndProvider.extract'
        );
        const samples = input instanceof Float32Array
          ? input
          : (input && input.samples instanceof Float32Array
            ? input.samples
            : buf);
        const out = frontend.extract(samples, 16000);
        __assert.ok(out && out.frames > 0 && out.bins > 0);
        __assert.ok(out.data instanceof Float32Array && out.data.length > 0);
        for (let j = 0; j < Math.min(32, out.data.length); j++) {
          __assert.ok(Number.isFinite(out.data[j]));
        }
        __assert.ok(out.summary && Number.isFinite(out.summary.rms));
        seenFrontends.add(frontend.id || activeFeId);
        return {
          command: 'go',
          rawLabel: 'go',
          confidence: 0.95,
          probs: { go: 0.95 },
          latencyMs: 0,
          misfired: false,
          reason: 'spy',
        };
      },
    });
    di.setModel('fe_spy_model');
    for (const fe of feList) {
      const feId = typeof fe === 'string' ? fe : fe.id;
      __assert.ok(feId, 'Built-in front-end missing id');
      activeFeId = feId;
      di.setFrontend(feId);
      __clock.advance(450);
      di.dispatchInput({ type: 'audio', samples: buf, sampleRate: 16000 });
    }
    __assert.ok(
      seenFrontends.size >= 2 && seenFrontends.size === feList.length,
      'Expected all built-in front-ends to be exercised'
    );

    // Pairwise custom DI provider
    let customCalls = 0;
    di.registerFrontend({
      id: 'pw_fe',
      name: 'PairwiseFE',
      nBins: 12,
      extract(samples) {
        customCalls++;
        return {
          frames: 10,
          bins: 12,
          data: new Float32Array(120),
          summary: { rms: 0.2, zcr: 0.1, highBandRatio: 0.2 },
        };
      }
    });
    di.registerModel({
      id: 'pw_model',
      name: 'PairwiseModel',
      defaultFrontendId: 'pw_fe',
      latencyMs: 0,
      predict(input, fe) {
        const samples = input instanceof Float32Array
          ? input
          : (input && input.samples instanceof Float32Array
            ? input.samples
            : null);
        if (samples) fe.extract(samples, 16000);
        return {
          command: 'right',
          rawLabel: 'right',
          confidence: 0.98,
          probs: { right: 0.98 },
          latencyMs: 0,
          misfired: false,
          reason: 'ok',
        };
      }
    });
    di.setFrontend('pw_fe');
    di.setModel('pw_model');
    __clock.advance(450);
    di.dispatchInput({ type: 'audio', samples: buf, sampleRate: 16000 });
    __assert.ok(customCalls >= 1, 'Custom frontend extract was not called');

    // Reset before Space toggle (0A auto-start safety) + Arrows + WASD
    document.getElementById('snake-reset').click();
    __clock.advance(450);
    const stEl = document.getElementById('snake-status');
    const logEl = document.getElementById('snake-cmd-log');
    __assert.strictEqual(stEl.textContent, 'Paused');

    const sendKey = (k) => {
      const evt = new KeyboardEvent(
        'keydown', { key: k, target: document.body }
      );
      window.dispatchEvent(evt);
      return evt;
    };
    sendKey(' ');
    __clock.advance(50);
    __assert.strictEqual(stEl.textContent, 'Running');

    for (const [k, expCmd] of [
      ['ArrowUp', 'up'],
      ['ArrowLeft', 'left'],
      ['ArrowDown', 'down'],
      ['ArrowRight', 'right'],
      ['w', 'up'],
      ['a', 'left'],
      ['s', 'down'],
      ['d', 'right'],
    ]) {
      const prevLog = logEl.textContent;
      const evt = sendKey(k);
      __assert.strictEqual(
        evt.defaultPrevented,
        true,
        'Expected preventDefault for key ' + k
      );
      __clock.advance(400);
      __assert.strictEqual(stEl.textContent, 'Running');
      __assert.ok(
        logEl.textContent !== prevLog
          || logEl.textContent.toLowerCase().includes(expCmd),
        'Expected command log update for key ' + k
      );
    }

    sendKey(' ');
    __clock.advance(50);
    __assert.strictEqual(stEl.textContent, 'Paused');

    // Mandatory Web Clip Replay + SNR Mixer (20 dB & -5 dB) via SpeechSnakeDI
    const panelDemo = document.getElementById('panel-demo');
    const panelBtns = Array.from(panelDemo.querySelectorAll('button'));
    const replayBtn = panelBtns.find(
      (b) => b.id !== 'snake-toggle'
        && b.getAttribute('role') !== 'tab'
        && /replay|clip|synthesize|test.*clip/i.test(b.textContent || b.id)
    );
    __assert.ok(replayBtn, 'Missing Clip Replay button in #panel-demo');
    const snrInput = panelDemo.querySelector('input[type="range"]')
      || Array.from(panelDemo.querySelectorAll('input')).find(
        (el) => /snr|noise|db/i.test(
          (el.id || '') + ' ' + (el.getAttribute('aria-label') || '')
        )
      );
    __assert.ok(snrInput, 'Missing SNR slider in #panel-demo');

    const clipSel = Array.from(panelDemo.querySelectorAll('select')).find(
      (s) => s.id !== 'snake-model'
        && Array.from(s.querySelectorAll('option')).some(
          (o) => /^(go|up|down|left|right|stop)$/i.test(
            (o.value || o.textContent || '').trim()
          )
        )
    );
    if (clipSel) {
      const goOpt = Array.from(clipSel.querySelectorAll('option')).find(
        (o) => /go/i.test(o.value || o.textContent || '')
      );
      if (goOpt) {
        clipSel.value = goOpt.value !== undefined ? goOpt.value : 'go';
        clipSel.dispatchEvent(new Event('change'));
      }
    }

    const clipEvents = [];
    di.registerModel({
      id: 'clip_spy_model',
      name: 'ClipSpyModel',
      defaultFrontendId: 'pw_fe',
      latencyMs: 0,
      predict(input, fe) {
        const samples = input instanceof Float32Array
          ? input
          : (input && input.samples instanceof Float32Array
            ? input.samples
            : buf);
        const feOut = fe.extract(samples, 16000);
        clipEvents.push({
          rms: feOut.summary.rms,
          len: feOut.data.length,
        });
        return {
          command: 'go',
          rawLabel: 'go',
          confidence: 0.94,
          probs: { go: 0.94 },
          latencyMs: 0,
          misfired: false,
          reason: 'clip_spy',
        };
      },
    });
    di.setModel('clip_spy_model');

    for (const snrVal of ['20', '-5']) {
      snrInput.value = snrVal;
      snrInput.dispatchEvent(new Event('input'));
      snrInput.dispatchEvent(new Event('change'));
      __clock.advance(450);
      replayBtn.click();
      __clock.advance(200);
      await Promise.resolve();
      await Promise.resolve();
    }
    __assert.ok(
      clipEvents.length >= 2,
      'Expected Clip Replay at 20 dB and -5 dB to invoke SpeechSnakeDI'
    );
    for (const ev of clipEvents) {
      __assert.ok(Number.isFinite(ev.rms) && ev.len > 0);
    }

    return { customCalls, clipCount: clipEvents.length };
    """
    out = _run_node_web_harness(js, media_mode="granted")
    assert out["result"]["customCalls"] >= 1
    assert out["result"]["clipCount"] >= 2


# ===========================================================================
# TIER 4: Real-World End-to-End Application Scenarios
# ===========================================================================


def test_tier4_scenario1_exp1_real_runs_and_estimates() -> None:
    _data_root, runs_root = _require_real_artifacts()
    gmm_dir = sorted(runs_root.glob("gmm_hmm*"))[-1]
    conf_dir = sorted(runs_root.glob("mel_conformer*"))[-1]

    for run_dir, model_tag in ((gmm_dir, "gmm"), (conf_dir, "conformer")):
        eval_dir = run_dir / "eval"
        if not (eval_dir / "eval_summary.json").is_file():
            eval_dir = run_dir
        summary = _assert_eval_outputs_schema(
            eval_dir,
            expected_num_samples=11005,
            expected_model_substr=model_tag,
        )
        assert summary["conditions"][0]["accuracy"] > 0.2


def test_tier4_scenario2_python_snake_noisy_session_with_distractors() -> None:
    from speech_kws.demo import (
        CommandGate,
        CommandPrediction,
        ComposedFrontendModelPredictor,
        SnakeGame,
        TorchFrontendAdapter,
    )

    class SpectralWordClassifier:
        """Simple spectral centroid rule classifier for real-audio testing."""

        def __init__(self) -> None:
            self.name = "spectral_centroid_kws"
            self.class_names = CLASSES_35

        def predict_logits_from_features(
            self, features: np.ndarray
        ) -> np.ndarray:
            logits = np.full(len(CLASSES_35), -5.0, dtype=np.float32)
            # Recover peak band index for synthetic multi-tone waveforms
            band_energy = features.mean(axis=0)
            best_bin = int(np.argmax(band_energy))
            word = (
                "go" if best_bin < 18 else ("up" if best_bin < 36 else "tree")
            )
            logits[CLASSES_35.index(word)] = 8.0
            return logits

    predictor = ComposedFrontendModelPredictor(
        frontend=_make_torch_frontend(
            TorchFrontendAdapter, "log_mel", LogMelFrontend()
        ),
        classifier=SpectralWordClassifier(),
    )
    gate = _make_command_gate(
        CommandGate, confidence_threshold=0.65, cooldown_ms=350.0
    )
    game = SnakeGame()
    rng = np.random.default_rng(42)
    noise = (0.1 * rng.normal(0.0, 1.0, size=CLIP_SAMPLES)).astype(np.float32)

    # 1) Start with noisy "go" (must genuinely gate and advance snake)
    go_noisy = mix_at_snr(_make_tone_waveform("backward"), noise, snr_db=20.0)
    pred_go = predictor.predict(go_noisy)
    assert isinstance(pred_go, CommandPrediction)
    assert pred_go.command == "go", f"Expected 'go', got {pred_go!r}"
    assert _gate_allows(gate, pred_go, now_ms=1000.0, waveform=go_noisy) is True
    game.apply_command(pred_go.command)
    head_before = game.head
    game.step()
    assert game.head == (head_before[0] + 1, head_before[1])

    # 2) Distractor "tree" must NOT steer snake
    tree_noisy = mix_at_snr(_make_tone_waveform("zero"), noise, snr_db=0.0)
    pred_tree = predictor.predict(tree_noisy)
    assert pred_tree.raw_label == "tree"
    assert not _gate_allows(gate, pred_tree, now_ms=1500.0, waveform=tree_noisy)

    # 3) Continue running into right wall -> game_over -> reset cleanly
    for _ in range(30):
        if game.game_over:
            break
        game.step()
    assert game.game_over
    game.reset()
    assert not game.game_over and game.score == 0


def test_tier4_scenario3_streamlit_full_user_session() -> None:
    at = _run_snake_apptest()

    # 1) Swap DI providers unconditionally
    fe_sel = _find_choice_widget(at, "log-mel", "log_mel", "sincnet", "mfcc")
    model_sel = _find_choice_widget(
        at, "deterministic", "conformer", "template", "gmm"
    )
    assert fe_sel is not None, "Missing DI front-end selector in snake_app.py"
    assert model_sel is not None, "Missing DI model selector in snake_app.py"
    fe_sel.set_value(fe_sel.options[-1])
    at.run()
    assert not at.exception
    model_sel.set_value(model_sel.options[0])
    at.run()
    assert not at.exception

    # 2) Play simulated buttons and verify observable UI/telemetry changes
    sim_w = _find_choice_widget(at, "sim", "keyboard", "button")
    if sim_w is not None:
        _select_option_matching(sim_w, "sim", "keyboard", "button")
        at.run()
        assert not at.exception
    for lbl in ("go", "up", "stop"):
        btn = _find_button(at, lbl)
        assert btn is not None, f"Missing simulated button {lbl!r}"
        before = _all_rendered_text(at)
        btn.click().run()
        assert not at.exception
        assert _all_rendered_text(at) != before, (
            f"Simulated button {lbl!r} produced no UI state change"
        )

    # 3) Clip replay + SNR slider + WAV upload
    snr_slider = _activate_clip_replay_mode(at)
    snr_slider.set_value(0)
    at.run()
    assert not at.exception
    wav_left = _make_wav_bytes(_make_tone_waveform("left"))
    _upload_wav_and_assert_changed(
        at, at.file_uploader[0], "left.wav", wav_left
    )

    # 4) Live mic upload fallback + reset
    _activate_live_mic_mode(at)
    wav_go = _make_wav_bytes(_make_tone_waveform("go"))
    _upload_wav_and_assert_changed(at, at.audio_input[0], "mic.wav", wav_go)

    reset_btn = _find_button(at, "reset")
    assert reset_btn is not None, "Missing reset button in snake_app.py"
    before_reset = _all_rendered_text(at)
    reset_btn.click().run()
    assert not at.exception
    assert _all_rendered_text(at) != before_reset


def test_tier4_scenario4_web_full_browser_session() -> None:
    js = """
    document.getElementById('tab-demo').click();
    const di = window.SpeechSnakeDI;
    __assert.ok(di, 'Missing window.SpeechSnakeDI');

    // 1) Inject custom DI provider
    let sessAudioCalls = 0;
    di.registerFrontend({
      id: 'sess_fe',
      name: 'SessionFE',
      nBins: 8,
      extract() {
        return {
          frames: 8,
          bins: 8,
          data: new Float32Array(64),
          summary: { rms: 0.25, zcr: 0.1, highBandRatio: 0.3 },
        };
      }
    });
    di.registerModel({
      id: 'sess_model',
      name: 'SessionModel',
      defaultFrontendId: 'sess_fe',
      latencyMs: 0,
      predict(input, fe) {
        const samples = input instanceof Float32Array
          ? input
          : (input && input.samples instanceof Float32Array
            ? input.samples
            : null);
        if (samples) {
          fe.extract(samples, 16000);
          sessAudioCalls += 1;
        }
        const isCmdObj = input && typeof input === 'object'
          && !(input instanceof Float32Array)
          && typeof input.command === 'string';
        const cmd = typeof input === 'string'
          ? input
          : (isCmdObj ? input.command : 'go');
        return {
          command: cmd,
          rawLabel: cmd,
          confidence: 0.99,
          probs: { [cmd]: 0.99 },
          latencyMs: 0,
          misfired: false,
          reason: 'ok',
        };
      }
    });
    di.setFrontend('sess_fe');
    di.setModel('sess_model');

    // 2) Dispatch start via DI, run to wall crash, reset, exercise Clip + SNR
    const stEl = document.getElementById('snake-status');
    di.dispatchInput({ type: 'command', command: 'go' });
    __clock.advance(50);
    __assert.strictEqual(stEl.textContent, 'Running');
    for (let i = 0; i < 25; i++) __clock.advance(200);
    __assert.strictEqual(stEl.textContent, 'Crashed!');

    document.getElementById('snake-reset').click();
    __clock.advance(450);
    __assert.strictEqual(stEl.textContent, 'Paused');

    const panelDemo = document.getElementById('panel-demo');
    const panelBtns = Array.from(panelDemo.querySelectorAll('button'));
    const replayBtn = panelBtns.find(
      (b) => b.id !== 'snake-toggle'
        && b.getAttribute('role') !== 'tab'
        && /replay|clip|synthesize|test.*clip/i.test(b.textContent || b.id)
    );
    __assert.ok(replayBtn, 'Missing Clip Replay button in #panel-demo');
    const snrInput = panelDemo.querySelector('input[type="range"]')
      || Array.from(panelDemo.querySelectorAll('input')).find(
        (el) => /snr|noise|db/i.test(
          (el.id || '') + ' ' + (el.getAttribute('aria-label') || '')
        )
      );
    __assert.ok(snrInput, 'Missing SNR slider in #panel-demo');

    for (const snrVal of ['20', '-5']) {
      snrInput.value = snrVal;
      snrInput.dispatchEvent(new Event('input'));
      snrInput.dispatchEvent(new Event('change'));
      __clock.advance(450);
      replayBtn.click();
      __clock.advance(200);
      await Promise.resolve();
      await Promise.resolve();
    }
    __assert.ok(sessAudioCalls >= 2, 'Expected Clip Replay DI audio calls');

    // 3) Toggle required mic on (mock stream granted) then off -> track.stop()
    const micBtn = panelBtns.find(
      (b) => b.getAttribute('role') !== 'tab'
        && /mic|microphone|live/i.test(b.textContent || b.id)
    );
    __assert.ok(micBtn, 'Missing Live Mic button in #panel-demo');
    micBtn.click();
    await Promise.resolve();
    await Promise.resolve();
    micBtn.click();
    await Promise.resolve();
    __assert.ok(
      __trackStopCalls() >= 1,
      'Expected MediaStreamTrack.stop() on mic off'
    );

    // 4) Reset cleanly
    document.getElementById('snake-reset').click();
    __assert.strictEqual(stEl.textContent, 'Paused');
    __assert.strictEqual(
      document.getElementById('snake-score').textContent, '0'
    );
    return { status: stEl.textContent, sessAudioCalls };
    """
    out = _run_node_web_harness(js, media_mode="granted")
    assert out["result"]["status"] == "Paused"
    assert out["result"]["sessAudioCalls"] >= 2


def test_tier4_scenario5_real_gsc_checkpoint_snake_integration() -> None:
    import joblib
    import pandas as pd

    from speech_kws.demo import (
        CommandGate,
        CommandPrediction,
        ConformerKWSPredictor,
        KWSAdapterPredictor,
        SnakeGame,
    )
    from speech_kws.models.gmm_hmm import GMMHMMCWS

    data_root, runs_root = _require_real_artifacts()
    gsc_dir = data_root / "raw" / "speech_commands_v0.02"
    manifest_df = pd.read_csv(data_root / "manifests" / "gsc_v2_manifest.csv")
    test_df = manifest_df[manifest_df["split"] == "test"]

    conf_ckpt = _find_checkpoint_in_run(
        sorted(runs_root.glob("mel_conformer*"))[-1], prefer=("best.pt",)
    )
    gmm_ckpt = _find_checkpoint_in_run(
        sorted(runs_root.glob("gmm_hmm*"))[-1],
        prefer=("gmm_hmm.joblib", "model.joblib", "best.joblib"),
    )

    state = torch.load(conf_ckpt, map_location="cpu", weights_only=False)
    conf_model = ConformerKWS(LogMelFrontend(), num_classes=35)
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                conf_sd = state[key]
                break
        else:
            conf_sd = state
        conf_model.load_state_dict(conf_sd)
    else:
        conf_model = state
    conf_model.eval()
    conf_pred = ConformerKWSPredictor(conf_model, class_names=CLASSES_35)

    if hasattr(GMMHMMCWS, "load") and callable(GMMHMMCWS.load):
        gmm_model = GMMHMMCWS.load(gmm_ckpt)
    else:
        loaded = joblib.load(gmm_ckpt)
        gmm_model = (
            loaded["model"]
            if isinstance(loaded, dict) and "model" in loaded
            else loaded
        )
    gmm_pred = KWSAdapterPredictor(gmm_model, class_names=CLASSES_35)

    steered_by_model: dict[str, int] = {
        conf_pred.name: 0,
        gmm_pred.name: 0,
    }
    head_moved = False
    now_ms = 5000.0

    for pred in (conf_pred, gmm_pred):
        gate = _make_command_gate(CommandGate)
        game = SnakeGame()
        for word in ("go", "up", "stop"):
            rows = test_df[test_df["word"] == word].head(5)
            assert not rows.empty, f"No test clips for {word!r}"
            for _, row in rows.iterrows():
                wav = (
                    load_wav_int16_fixed(gsc_dir / row["rel_path"]).astype(
                        np.float32
                    )
                    / 32768.0
                )
                out = pred.predict(wav, sample_rate=SAMPLE_RATE)
                assert np.isfinite(out.confidence)
                now_ms += 500.0
                if out.command in SNAKE_COMMANDS and _gate_allows(
                    gate, out, now_ms=now_ms, waveform=wav
                ):
                    steered_by_model[pred.name] += 1
                    prev_head = game.head
                    game.apply_command(out.command)
                    game.step()
                    if game.head != prev_head:
                        head_moved = True
                    break

    assert steered_by_model[conf_pred.name] >= 1, (
        f"Conformer failed to steer SnakeGame on real GSC clips: "
        f"{steered_by_model}"
    )
    assert steered_by_model[gmm_pred.name] >= 1, (
        f"GMM-HMM failed to steer SnakeGame on real GSC clips: "
        f"{steered_by_model}"
    )
    assert head_moved, "Real GSC predictions never displaced SnakeGame.head"

    tree_row = test_df[test_df["word"] == "tree"].iloc[0]
    tree_wav = (
        load_wav_int16_fixed(gsc_dir / tree_row["rel_path"]).astype(np.float32)
        / 32768.0
    )
    gate = _make_command_gate(CommandGate)
    for idx, pred in enumerate((conf_pred, gmm_pred)):
        out = pred.predict(tree_wav, sample_rate=SAMPLE_RATE)
        assert np.isfinite(out.confidence)
        if out.raw_label not in SNAKE_COMMANDS:
            assert not _gate_allows(
                gate, out, now_ms=10_000.0 + idx * 500.0, waveform=tree_wav
            )
    tree_det = CommandPrediction(
        command=None,
        raw_label="tree",
        confidence=0.99,
        probs={"tree": 0.99},
        latency_ms=1.0,
        frontend_features=None,
        model_name="real_tree_probe",
        frontend_name="log_mel",
        reason="non_snake",
    )
    assert not _gate_allows(gate, tree_det, now_ms=12_000.0, waveform=tree_wav)
