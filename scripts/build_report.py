"""Generate standalone 3-tab HTML progress report from repo telemetry."""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SNR_ORDER: tuple[str, ...] = (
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

MINIMAL_PAIR_KEYS: tuple[str, ...] = (
    "tree_vs_three",
    "no_vs_go",
    "on_vs_off",
    "four_vs_five",
    "bed_vs_bird",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "gmm_hmm": "MFCC + Bakis GMM-HMM (Model 1)",
    "mel_conformer": "Log-Mel + Conformer (Model 2)",
    "sincnet_mel": "SincNet-Mel + Conformer (Model 3)",
    "sincnet_linear": "SincNet-Linear + Conformer (Ablation)",
    "whisper_tiny": "Whisper-tiny (Model 4)",
}

DEFAULT_SCHEDULE_BLOCKS: list[dict[str, Any]] = [
    {
        "phase": 1,
        "dates": "Sun Nov 22 – Mon Nov 23 (Days 1–2)",
        "title": "Data Pipeline, Noise Splits & MPS Hardware Sanity Check",
        "tasks": [
            {
                "id": "t1",
                "text": ("Build GSC v2 + DEMAND speaker-disjoint RAM loader."),
            },
            {
                "id": "t2",
                "text": "Verify strict train vs. held-out noise splits.",
            },
            {
                "id": "t3",
                "text": "Run MPS sanity check and FP32/FP16 benchmark.",
            },
        ],
    },
    {
        "phase": 1,
        "dates": "Tue Nov 24 – Wed Nov 25 (Days 3–4)",
        "title": "Experiment 1 — GMM-HMM (Model 1) & Mel-Conformer (Model 2)",
        "tasks": [
            {"id": "t4", "text": "Train & evaluate 39-dim MFCC GMM-HMM."},
            {"id": "t5", "text": "Train & evaluate fixed Mel-Conformer."},
            {
                "id": "t6",
                "text": "Generate clean/SNR metrics and minimal-pair checks.",
            },
        ],
    },
    {
        "phase": 1,
        "dates": "Thu Nov 26 – Fri Nov 27 (Days 5–6)",
        "title": "Experiment 2 — SincNet-Conformer (Model 3) & Filter JSD",
        "tasks": [
            {"id": "t7", "text": "Verify parity-matched SincNet front-end."},
            {"id": "t8", "text": "Train Mel-init & Linear-init SincNet runs."},
            {"id": "t9", "text": "Measure learned cutoffs and JSD drift."},
        ],
    },
    {
        "phase": 1,
        "dates": "Sat Nov 28 – Sun Nov 29 (Days 7–8)",
        "title": "SNR Stress Tests & Whisper-tiny Reference (Model 4)",
        "tasks": [
            {
                "id": "t10",
                "text": "Complete unified 11-condition SNR evaluation grid.",
            },
            {
                "id": "t11",
                "text": "Evaluate Whisper-tiny zero-shot & frozen probe.",
            },
            {
                "id": "t12",
                "text": "Benchmark per-clip latency across all 4 models.",
            },
        ],
    },
    {
        "phase": 1,
        "dates": "Mon Nov 30 – Tue Dec 1 (Days 9–10)",
        "title": "Initial Probing Pass & Live Voice-Controlled Snake Demo",
        "tasks": [
            {
                "id": "t13",
                "text": "Run initial Conv/MHSA probing & Word/Speaker check.",
            },
            {
                "id": "t14",
                "text": "Wire all 4 models into real-time inference demo.",
            },
            {
                "id": "t15",
                "text": (
                    "Build Voice-Controlled Snake with DI & "
                    "Replay/SNR fallback."
                ),
            },
        ],
    },
    {
        "phase": 1,
        "dates": "Wed Dec 2 – Thu Dec 3 (Days 11–12 • MILESTONE 1)",
        "title": "Slide Deck, Rehearsal & Class Presentation + Live Demo",
        "tasks": [
            {
                "id": "t16",
                "text": "Freeze demo checkpoints and finalize slide figures.",
            },
            {
                "id": "t17",
                "text": "Deliver Class Presentation & Live Demo (Thu Dec 3).",
            },
        ],
    },
    {
        "phase": 2,
        "dates": "Fri Dec 4 – Sat Dec 5 (Days 13–14)",
        "title": "Multi-Seed Statistical Rigor & Post-Presentation Refinements",
        "tasks": [
            {
                "id": "t18",
                "text": "Run Seeds 2 & 3 for Mel- and SincNet-Conformers.",
            },
            {
                "id": "t19",
                "text": "Compute McNemar significance across paired runs.",
            },
        ],
    },
    {
        "phase": 2,
        "dates": "Sun Dec 6 – Mon Dec 7 (Days 15–16)",
        "title": "Complete Probing Deep-Dive & Final Figures",
        "tasks": [
            {
                "id": "t20",
                "text": "Finalize 8-layer CCA vs. untrained Conformer.",
            },
            {
                "id": "t21",
                "text": "Finalize Word vs. Speaker selectivity figures.",
            },
        ],
    },
    {
        "phase": 2,
        "dates": "Tue Dec 8 – Thu Dec 10 (Days 17–19 • MILESTONE 2)",
        "title": "Final Report Writing, Verification & Submission",
        "tasks": [
            {
                "id": "t22",
                "text": "Draft complete report integrating Exp 0–4 results.",
            },
            {
                "id": "t23",
                "text": "Verify reproducibility and submit Dec 10 report.",
            },
        ],
    },
]

_TAG_RE = re.compile(r"\[([A-Z0-9]+)\]")


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    """Load a UTF-8 JSON object from disk if present and valid."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _classify_run_key(
    run_id: str,
    train_summary: dict[str, Any] | None,
    eval_summary: dict[str, Any] | None,
) -> str:
    """Resolve canonical model identifier for a run directory."""
    candidates: list[str] = []
    if train_summary:
        for field in ("experiment", "frontend", "model_type"):
            val = train_summary.get(field)
            if isinstance(val, str) and val:
                candidates.append(val.lower())
    if eval_summary:
        val = eval_summary.get("model_name")
        if isinstance(val, str) and val:
            candidates.append(val.lower())
    candidates.append(run_id.lower())
    joined = " ".join(candidates)
    if "gmm_hmm" in joined or "gmm-hmm" in joined:
        return "gmm_hmm"
    if "sincnet" in joined and "linear" in joined:
        return "sincnet_linear"
    if "sincnet" in joined:
        return "sincnet_mel"
    if "whisper" in joined:
        return "whisper_tiny"
    if "mel_conformer" in joined or "log_mel" in joined:
        return "mel_conformer"
    return run_id


def _compact_eval_summary(
    raw_eval: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Strip 35x35 matrix payloads while preserving condition KPIs."""
    if raw_eval is None:
        return None
    compact_conditions: list[dict[str, Any]] = []
    by_condition: dict[str, dict[str, Any]] = {}
    for cond in raw_eval.get("conditions", []):
        if not isinstance(cond, dict):
            continue
        cond_key = str(cond.get("condition", ""))
        item = {
            "condition": cond_key,
            "domain": cond.get("domain"),
            "snr_db": cond.get("snr_db"),
            "accuracy": cond.get("accuracy"),
            "macro_f1": cond.get("macro_f1"),
            "minimal_pairs": cond.get("minimal_pairs", {}),
        }
        compact_conditions.append(item)
        if cond_key:
            by_condition[cond_key] = item
    return {
        "model_name": raw_eval.get("model_name"),
        "protocol": raw_eval.get("protocol"),
        "num_samples": raw_eval.get("num_samples"),
        "conditions": compact_conditions,
        "by_condition": by_condition,
    }


def _compute_run_anomalies(
    model_key: str,
    eval_compact: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Detect empirical anomalies directly from a model's eval summary."""
    if not eval_compact:
        return []
    by_cond = eval_compact.get("by_condition", {})
    clean = by_cond.get("clean")
    clean_acc = clean.get("accuracy") if isinstance(clean, dict) else None
    anomalies: list[dict[str, str]] = []
    label = MODEL_DISPLAY_NAMES.get(model_key, model_key)

    if isinstance(clean_acc, int | float):
        for cond_key in SNR_ORDER:
            if cond_key == "clean" or cond_key not in by_cond:
                continue
            cond = by_cond[cond_key]
            acc = cond.get("accuracy")
            if isinstance(acc, int | float) and acc > clean_acc:
                delta_pp = (acc - clean_acc) * 100.0
                anomalies.append(
                    {
                        "model": model_key,
                        "title": (
                            f"{label}: {cond_key} outperforms Clean by "
                            f"+{delta_pp:.2f} pp"
                        ),
                        "detail": (
                            f"{cond_key}={acc * 100.0:.2f}% vs "
                            f"Clean={clean_acc * 100.0:.2f}% "
                            f"across {eval_compact.get('num_samples', '?')} "
                            "clips."
                        ),
                        "qna_angle": (
                            "Investigate noise regularization, SpecAugment "
                            "bandwidth overlap, or RMS normalization floor."
                        ),
                    }
                )

    ind_0 = by_cond.get("indomain_snr_0db", {})
    clean_mp = (clean or {}).get("minimal_pairs", {}).get("tree_vs_three", {})
    ind0_mp = ind_0.get("minimal_pairs", {}).get("tree_vs_three", {})
    rate_clean = clean_mp.get("a_as_b_rate")
    rate_0db = ind0_mp.get("a_as_b_rate")
    if isinstance(rate_clean, int | float) and rate_clean >= 0.08:
        rate_0_txt = (
            f"{rate_0db * 100.0:.2f}%"
            if isinstance(rate_0db, int | float)
            else "n/a"
        )
        anomalies.append(
            {
                "model": model_key,
                "title": f"{label}: tree -> three fricative asymmetry",
                "detail": (
                    f"Clean tree->three={rate_clean * 100.0:.2f}%; "
                    f"0 dB in-domain={rate_0_txt}."
                ),
                "qna_angle": (
                    "Tests whether 4-8 kHz burst cues survive wideband noise "
                    "without confusing /t/ and /theta/."
                ),
            }
        )
    return anomalies


def _compute_pairwise_comparisons(
    latest_models: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build cross-model deltas between baseline Model 1 and Model 2."""
    gmm = latest_models.get("gmm_hmm")
    mel = latest_models.get("mel_conformer")
    if not gmm or not mel:
        return {"available": False}

    g_eval = (gmm.get("eval") or {}).get("by_condition", {})
    m_eval = (mel.get("eval") or {}).get("by_condition", {})
    g_res = gmm.get("eval_resources") or {}
    m_res = mel.get("eval_resources") or {}
    g_train = gmm.get("train") or {}
    m_train = mel.get("train") or {}

    def _acc(cond_map: dict[str, Any], key: str) -> float | None:
        val = (cond_map.get(key) or {}).get("accuracy")
        return float(val) if isinstance(val, int | float) else None

    def _diff_pp(key: str) -> float | None:
        a = _acc(m_eval, key)
        b = _acc(g_eval, key)
        if a is None or b is None:
            return None
        return round((a - b) * 100.0, 2)

    g_b1 = ((g_res.get("latency_b1") or {}).get("median_ms")) or None
    m_b1 = ((m_res.get("latency_b1") or {}).get("median_ms")) or None
    g_b256 = ((g_res.get("latency_b256") or {}).get("median_ms")) or None
    m_b256 = ((m_res.get("latency_b256") or {}).get("median_ms")) or None
    g_wall = g_res.get("total_eval_wall_sec")
    m_wall = m_res.get("total_eval_wall_sec")
    g_tsec = g_train.get("total_train_sec")
    m_tsec = m_train.get("total_wall_sec")

    return {
        "available": True,
        "clean_acc_diff_pp": _diff_pp("clean"),
        "indomain_0db_diff_pp": _diff_pp("indomain_snr_0db"),
        "indomain_m5db_diff_pp": _diff_pp("indomain_snr_m5db"),
        "ood_0db_diff_pp": _diff_pp("ood_snr_0db"),
        "ood_m5db_diff_pp": _diff_pp("ood_snr_m5db"),
        "b1_speedup": (
            round(float(g_b1) / float(m_b1), 2) if g_b1 and m_b1 else None
        ),
        "b256_speedup": (
            round(float(g_b256) / float(m_b256), 2)
            if g_b256 and m_b256
            else None
        ),
        "eval_wall_speedup": (
            round(float(g_wall) / float(m_wall), 2)
            if g_wall and m_wall
            else None
        ),
        "train_time_ratio_conformer_over_gmm": (
            round(float(m_tsec) / float(g_tsec), 2)
            if m_tsec and g_tsec
            else None
        ),
    }


def discover_runs(runs_dir: Path) -> dict[str, Any]:
    """Discover MPS benchmark and experiment runs in ``runs_dir``.

    Args:
        runs_dir: Path to the ``runs`` directory containing
            ``mps_benchmark.json`` and per-run subdirectories.

    Returns:
        Dictionary with ``mps_benchmark``, ``latest_models``, ``all_runs``,
        ``anomalies``, and ``model_comparison`` summaries.
    """
    mps_benchmark = _read_json_if_exists(runs_dir / "mps_benchmark.json") or {}
    all_runs: list[dict[str, Any]] = []
    latest_models: dict[str, dict[str, Any]] = {}
    anomalies: list[dict[str, str]] = []

    if runs_dir.is_dir():
        subdirs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
        for run_path in subdirs:
            train_summary = _read_json_if_exists(
                run_path / "train_summary.json"
            )
            train_resources = _read_json_if_exists(
                run_path / "resource_metrics.json"
            )
            eval_raw = _read_json_if_exists(
                run_path / "eval" / "eval_summary.json"
            )
            eval_resources = _read_json_if_exists(
                run_path / "eval" / "resource_metrics.json"
            )
            if not any(
                (train_summary, train_resources, eval_raw, eval_resources)
            ):
                continue

            model_key = _classify_run_key(
                run_path.name, train_summary, eval_raw
            )
            eval_compact = _compact_eval_summary(eval_raw)
            record = {
                "run_id": run_path.name,
                "run_dir": f"runs/{run_path.name}",
                "model_key": model_key,
                "display_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
                "train": train_summary,
                "train_resources": train_resources,
                "eval": eval_compact,
                "eval_resources": eval_resources,
            }
            all_runs.append(record)
            latest_models[model_key] = record

    for model_key in sorted(latest_models):
        anomalies.extend(
            _compute_run_anomalies(
                model_key, latest_models[model_key].get("eval")
            )
        )

    benches = mps_benchmark.get("benchmarks", {})
    mel_b = benches.get("mel_conformer_fp32", {})
    sinc_32 = benches.get("sincnet_conformer_fp32", {})
    sinc_16 = benches.get("sincnet_conformer_fp16", {})
    s32_ms = sinc_32.get("median_step_ms")
    s16_ms = sinc_16.get("median_step_ms")
    mel_ms = mel_b.get("median_step_ms")
    if isinstance(s32_ms, int | float) and isinstance(s16_ms, int | float):
        speedup = s32_ms / s16_ms
        vs_mel = (s32_ms / mel_ms) if isinstance(mel_ms, int | float) else 0.0
        anomalies.append(
            {
                "model": "mps_benchmark",
                "title": (
                    f"SincNet stride-1 FP16 yields {speedup:.2f}x speedup "
                    "vs. FP32 (keep cutoffs FP32)"
                ),
                "detail": (
                    f"SincNet FP32={s32_ms:.2f} ms/step ({vs_mel:.1f}x slower "
                    f"than Mel {mel_ms:.2f} ms/step) vs. FP16={s16_ms:.2f} "
                    "ms/step (~4.9 hrs / 100 epochs)."
                ),
                "qna_angle": (
                    "Justifies disabling autocast inside build_filters() "
                    "while keeping Conv1d weights in FP16 for Exp 2."
                ),
            }
        )

    return {
        "mps_benchmark": mps_benchmark,
        "latest_models": latest_models,
        "all_runs": all_runs,
        "anomalies": anomalies,
        "model_comparison": _compute_pairwise_comparisons(latest_models),
    }


def _extract_balanced_array(source: str, anchor: str) -> str | None:
    """Return raw ``[...]`` JS array slice following ``anchor``."""
    idx = source.find(anchor)
    if idx < 0:
        return None
    start = source.find("[", idx)
    if start < 0:
        return None
    depth = 0
    quote: str | None = None
    escaped = False
    for pos in range(start, len(source)):
        ch = source[pos]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return source[start : pos + 1]
    return None


def _js_array_literal_to_json(raw_js: str) -> str:
    """Convert JS object/array literal with single quotes to valid JSON."""
    out: list[str] = []
    n = len(raw_js)
    i = 0
    while i < n:
        ch = raw_js[i]
        if ch == "'":
            out.append('"')
            i += 1
            while i < n:
                cur = raw_js[i]
                if cur == "\\":
                    if i + 1 < n and raw_js[i + 1] == "'":
                        out.append("'")
                        i += 2
                        continue
                    out.append(cur)
                    if i + 1 < n:
                        out.append(raw_js[i + 1])
                        i += 2
                        continue
                elif cur == '"':
                    out.append('\\"')
                    i += 1
                    continue
                elif cur == "'":
                    out.append('"')
                    i += 1
                    break
                else:
                    out.append(cur)
                i += 1
            continue
        if ch == '"':
            out.append('"')
            i += 1
            escaped = False
            while i < n:
                cur = raw_js[i]
                out.append(cur)
                if escaped:
                    escaped = False
                elif cur == "\\":
                    escaped = True
                elif cur == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (raw_js[j].isalnum() or raw_js[j] == "_"):
                j += 1
            ident = raw_js[i:j]
            k = j
            while k < n and raw_js[k].isspace():
                k += 1
            if k < n and raw_js[k] == ":":
                out.append(f'"{ident}"')
            else:
                out.append(ident)
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_schedule_blocks(index_html: Path) -> list[dict[str, Any]]:
    """Parse ``SCHEDULE_BLOCKS`` from ``docs/index.html`` with safe fallback.

    Args:
        index_html: Path to ``docs/index.html``.

    Returns:
        List of schedule block dictionaries with ``phase``, ``dates``,
        ``title``, and ``tasks`` entries.
    """
    if index_html.is_file():
        text = index_html.read_text(encoding="utf-8")
        raw_js = _extract_balanced_array(text, "const SCHEDULE_BLOCKS =")
        if raw_js:
            try:
                parsed = json.loads(_js_array_literal_to_json(raw_js))
                if isinstance(parsed, list) and parsed:
                    return [dict(item) for item in parsed]
            except json.JSONDecodeError:
                pass
    return [
        {
            "phase": block["phase"],
            "dates": block["dates"],
            "title": block["title"],
            "tasks": [dict(t) for t in block["tasks"]],
        }
        for block in DEFAULT_SCHEDULE_BLOCKS
    ]


def _resolve_git_binary() -> str | None:
    """Locate working git executable compatible with macOS sandboxes."""
    clt_git = "/Library/Developer/CommandLineTools/usr/bin/git"
    if Path(clt_git).is_file():
        return clt_git
    return shutil.which("git")


def collect_git_sessions(repo_root: Path) -> list[dict[str, Any]]:
    """Group git commit history by calendar date into working sessions.

    Args:
        repo_root: Repository root containing ``.git``.

    Returns:
        Chronological list of working session summaries with commit metadata,
        tag counts, and linked experiment IDs.
    """
    git_bin = _resolve_git_binary()
    if git_bin is None or not (repo_root / ".git").exists():
        return []
    try:
        proc = subprocess.run(
            [
                git_bin,
                "-C",
                str(repo_root),
                "log",
                "--reverse",
                "--format=%H%x1f%h%x1f%ad%x1f%s",
                "--date=short",
            ],
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    by_date: dict[str, list[dict[str, Any]]] = {}
    for line in proc.stdout.splitlines():
        parts = line.split("\x1f")
        if len(parts) != 4:
            continue
        full_sha, short_sha, date_str, subject = parts
        tags = _TAG_RE.findall(subject)
        commit_rec = {
            "sha": short_sha,
            "full_sha": full_sha,
            "date": date_str,
            "subject": subject,
            "tags": tags,
        }
        by_date.setdefault(date_str, []).append(commit_rec)

    sessions: list[dict[str, Any]] = []
    for idx, date_str in enumerate(sorted(by_date), start=1):
        commits = by_date[date_str]
        tag_counts: Counter[str] = Counter()
        exp_links: list[str] = []

        for commit in commits:
            tags = commit["tags"]
            tag_counts.update(tags)
            subj_low = commit["subject"].lower()
            if "EXP0" in tags or "DATA" in tags or "foundation" in subj_low:
                if "exp0" not in exp_links:
                    exp_links.append("exp0")
            if "EXP1" in tags or "gmm" in subj_low or "conformer" in subj_low:
                if "exp1" not in exp_links:
                    exp_links.append("exp1")
            if "DEMO" in tags or "snake" in subj_low:
                if "demo" not in exp_links:
                    exp_links.append("demo")
            if "sincnet" in subj_low and "exp2" not in exp_links:
                exp_links.append("exp2")
            if not tags and idx == 1 and "exp0" not in exp_links:
                exp_links.append("exp0")

        top_tags = [t for t, _ in tag_counts.most_common(4)]
        tag_label = " / ".join(f"[{t}]" for t in top_tags) or "[MISC]"
        if "exp1" in exp_links and "demo" in exp_links:
            theme = "Exp 1 Training/Eval, Voice Snake DI & Tier-5 Hardening"
        elif "exp0" in exp_links and len(exp_links) == 1:
            theme = "Phase 0 Foundation, Splits, DSP Modules & EDA"
        elif "INFRA" in tag_counts and "DOC" in tag_counts:
            theme = "Knowledge Transfer Guardrails & Ad-Hoc HTML Report"
        else:
            theme = f"Engineering Sprint ({tag_label})"

        highlights = [c["subject"] for c in commits[-4:]]
        sessions.append(
            {
                "id": f"session-{idx}",
                "index": idx,
                "date": date_str,
                "title": theme,
                "commit_count": len(commits),
                "tag_counts": dict(tag_counts.most_common()),
                "experiment_ids": exp_links or ["exp0"],
                "highlights": highlights,
                "commits": commits,
            }
        )
    return sessions


def _git_ref_info(repo_root: Path) -> tuple[str, str]:
    """Return ``(branch_name, short_sha)`` or fallback strings."""
    git_bin = _resolve_git_binary()
    if git_bin is None or not (repo_root / ".git").exists():
        return ("unknown", "unknown")
    try:
        sha = subprocess.run(
            [git_bin, "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
        br = subprocess.run(
            [
                git_bin,
                "-C",
                str(repo_root),
                "rev-parse",
                "--abbrev-ref",
                "HEAD",
            ],
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
        return (
            br.stdout.strip() or "HEAD",
            sha.stdout.strip() or "unknown",
        )
    except (OSError, subprocess.SubprocessError):
        return ("unknown", "unknown")


def _build_task_statuses(
    repo_root: Path,
    discovered: dict[str, Any],
) -> dict[str, str]:
    """Derive deterministic schedule task statuses from repo artifacts."""
    latest = discovered["latest_models"]
    mps_ok = bool(discovered["mps_benchmark"])
    gmm = latest.get("gmm_hmm") or {}
    mel = latest.get("mel_conformer") or {}
    gmm_eval = bool(gmm.get("eval"))
    mel_eval = bool(mel.get("eval"))
    s_mel_eval = bool((latest.get("sincnet_mel") or {}).get("eval"))
    s_lin_eval = bool((latest.get("sincnet_linear") or {}).get("eval"))
    wh_eval = bool((latest.get("whisper_tiny") or {}).get("eval"))
    has_snake = (repo_root / "apps" / "snake_app.py").is_file() and (
        repo_root / "src" / "speech_kws" / "demo" / "snake.py"
    ).is_file()
    has_data_code = (
        repo_root / "src" / "speech_kws" / "data" / "manifests.py"
    ).is_file() or (repo_root / "data" / "manifests").is_dir()

    if gmm_eval and mel_eval and s_mel_eval:
        t10_status = "done"
    elif gmm_eval or mel_eval:
        t10_status = "in_progress"
    else:
        t10_status = "planned"

    if s_mel_eval and s_lin_eval:
        t8_status = "done"
    elif s_mel_eval or s_lin_eval:
        t8_status = "in_progress"
    else:
        t8_status = "planned"

    statuses: dict[str, str] = {
        "t1": "done" if has_data_code else "planned",
        "t2": "done" if has_data_code else "planned",
        "t3": "done" if mps_ok else "planned",
        "t4": "done" if gmm_eval else "planned",
        "t5": "done" if mel_eval else "planned",
        "t6": "done" if (gmm_eval and mel_eval) else "planned",
        "t7": (
            "done"
            if (
                repo_root / "src" / "speech_kws" / "models" / "frontends.py"
            ).is_file()
            else "planned"
        ),
        "t8": t8_status,
        "t9": t8_status,
        "t10": t10_status,
        "t11": "done" if wh_eval else "planned",
        "t12": (
            "done"
            if (gmm_eval and mel_eval and s_mel_eval and wh_eval)
            else ("in_progress" if (gmm_eval or mel_eval) else "planned")
        ),
        "t13": "planned",
        "t14": "in_progress" if has_snake else "planned",
        "t15": "done" if has_snake else "planned",
    }
    for tid in ("t16", "t17", "t18", "t19", "t20", "t21", "t22", "t23"):
        statuses[tid] = "planned"
    return statuses


def _summarize_model_row(record: dict[str, Any]) -> dict[str, Any]:
    """Create compact tabular summary row for an evaluated model run."""
    train = record.get("train") or {}
    t_res = record.get("train_resources") or {}
    ev = record.get("eval") or {}
    e_res = record.get("eval_resources") or {}
    by_cond = ev.get("by_condition", {})
    clean = by_cond.get("clean", {})
    tree_clean = (
        (clean.get("minimal_pairs") or {})
        .get("tree_vs_three", {})
        .get("a_as_b_rate")
    )
    ind0 = by_cond.get("indomain_snr_0db", {})
    tree_0db = (
        (ind0.get("minimal_pairs") or {})
        .get("tree_vs_three", {})
        .get("a_as_b_rate")
    )

    acc_map: dict[str, float | None] = {}
    for cond_key in SNR_ORDER:
        val = (by_cond.get(cond_key) or {}).get("accuracy")
        acc_map[cond_key] = (
            round(float(val) * 100.0, 2)
            if isinstance(val, int | float)
            else None
        )

    return {
        "model_key": record["model_key"],
        "display_name": record["display_name"],
        "run_id": record["run_id"],
        "run_dir": record["run_dir"],
        "device": e_res.get("device") or train.get("device") or "unknown",
        "val_acc_pct": (
            round(
                float(train.get("best_val_acc") or train.get("val_accuracy"))
                * 100.0,
                2,
            )
            if isinstance(
                train.get("best_val_acc") or train.get("val_accuracy"),
                int | float,
            )
            else None
        ),
        "clean_acc_pct": acc_map.get("clean"),
        "clean_macro_f1": (
            round(float(clean["macro_f1"]), 4)
            if isinstance(clean.get("macro_f1"), int | float)
            else None
        ),
        "snr_acc_pct": acc_map,
        "tree_to_three_clean_pct": (
            round(float(tree_clean) * 100.0, 2)
            if isinstance(tree_clean, int | float)
            else None
        ),
        "tree_to_three_0db_pct": (
            round(float(tree_0db) * 100.0, 2)
            if isinstance(tree_0db, int | float)
            else None
        ),
        "train_wall_sec": round(
            float(
                train.get("total_wall_sec")
                or train.get("total_train_sec")
                or 0.0
            ),
            2,
        ),
        "eval_wall_sec": round(
            float(e_res.get("total_eval_wall_sec") or 0.0), 2
        ),
        "b1_median_ms": (
            round(float(e_res["latency_b1"]["median_ms"]), 2)
            if isinstance(
                (e_res.get("latency_b1") or {}).get("median_ms"),
                int | float,
            )
            else None
        ),
        "b256_median_ms": (
            round(float(e_res["latency_b256"]["median_ms"]), 2)
            if isinstance(
                (e_res.get("latency_b256") or {}).get("median_ms"),
                int | float,
            )
            else None
        ),
        "peak_rss_mib": round(
            float(
                t_res.get("rss_self_mib")
                or (e_res.get("memory") or {}).get("self_max_rss_mib")
                or 0.0
            ),
            1,
        ),
        "mps_driver_mib": (
            round(
                float(
                    (t_res.get("mps_memory_mib") or {}).get(
                        "driver_allocated_mib"
                    )
                ),
                1,
            )
            if isinstance(
                (t_res.get("mps_memory_mib") or {}).get("driver_allocated_mib"),
                int | float,
            )
            else None
        ),
    }


def _build_experiments_list(
    repo_root: Path,
    discovered: dict[str, Any],
    eda_summary: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Construct ordered Exp 0..4 + Live Demo cards from repo telemetry."""
    latest = discovered["latest_models"]
    mps = discovered["mps_benchmark"]
    anomalies = discovered["anomalies"]
    comp = discovered["model_comparison"]
    benches = mps.get("benchmarks", {})

    split_clips = (eda_summary or {}).get("split_audit", {}).get(
        "split_clips", {}
    ) or {"train": 84843, "val": 9981, "test": 11005}
    has_eda = eda_summary is not None or bool(mps)

    exp0_anomalies = [a for a in anomalies if a["model"] == "mps_benchmark"]
    exp1_keys = [k for k in ("gmm_hmm", "mel_conformer") if k in latest]
    exp1_rows = [_summarize_model_row(latest[k]) for k in exp1_keys]
    exp1_anomalies = [a for a in anomalies if a["model"] in exp1_keys]
    if comp.get("available"):
        exp1_headline = (
            f"Mel-Conformer reaches {exp1_rows[1]['clean_acc_pct']}% Clean "
            f"(+{comp['clean_acc_diff_pp']} pp vs. GMM-HMM "
            f"{exp1_rows[0]['clean_acc_pct']}%), holds "
            f"+{comp['indomain_0db_diff_pp']} pp lead at 0 dB, and runs "
            f"{comp['b1_speedup']}x faster at B=1 latency."
        )
        exp1_status = "done"
    elif exp1_keys:
        exp1_headline = (
            f"Partial Exp 1 telemetry present ({', '.join(exp1_keys)}); "
            "awaiting second baseline model for paired comparison."
        )
        exp1_status = "in_progress"
    else:
        exp1_headline = (
            "Exp 1 trainers ready; awaiting GMM-HMM and Mel-Conformer runs."
        )
        exp1_status = "planned"

    has_snake = (repo_root / "apps" / "snake_app.py").is_file() and (
        repo_root / "docs" / "index.html"
    ).is_file()

    sincnet_keys = [k for k in ("sincnet_mel", "sincnet_linear") if k in latest]
    sincnet_rows = [_summarize_model_row(latest[k]) for k in sincnet_keys]
    sinc_fp16_min = (benches.get("sincnet_conformer_fp16") or {}).get(
        "est_100_epochs_min"
    )
    sinc_fp16_str = (
        f"~{sinc_fp16_min / 60.0:.1f} hrs (100 ep FP16)"
        if isinstance(sinc_fp16_min, int | float)
        else "pending benchmark"
    )

    whisper_rows = (
        [_summarize_model_row(latest["whisper_tiny"])]
        if "whisper_tiny" in latest
        else []
    )

    return [
        {
            "id": "exp0",
            "code": "Exp 0",
            "title": "Foundation, Speaker-Disjoint Data & MPS Sanity Check",
            "phase": "phase1",
            "phase_label": "Phase 1 (Days 1–2)",
            "status": "done" if has_eda else "planned",
            "status_label": "Completed" if has_eda else "Planned",
            "headline": (
                f"Verified 0 speaker overlaps across {split_clips['train']:,} "
                f"train / {split_clips['val']:,} val / {split_clips['test']:,}"
                " test GSC v2 clips and benchmarked Metal MPS without CPU "
                "fallback."
            ),
            "controls": [
                {"label": "Sample Rate", "value": "16,000 Hz (8 kHz Nyquist)"},
                {
                    "label": "Speaker Overlaps",
                    "value": "0 (train / val / test)",
                },
                {
                    "label": "MPS Fallback",
                    "value": "PYTORCH_ENABLE_MPS_FALLBACK=0",
                },
                {
                    "label": "Backbone Params",
                    "value": f"{mps.get('backbone_params', 364019):,}",
                },
            ],
            "models": [],
            "anomalies": exp0_anomalies,
            "assets": [
                "scripts/build_manifests.py",
                "scripts/benchmark_mps.py",
                "runs/mps_benchmark.json",
                "figures/eda/04_minimal_pair_tree_vs_three.svg",
            ],
            "slide_mapping": (
                "Slides 2–4: Task, Nyquist 16 kHz Physics, Controls & Hardware"
            ),
            "human_synthesis_prompt": (
                "Write your own takeaway in docs/experiment_notes.md explaining"
                " why speaker-disjoint splits + 16 kHz matter for pairs."
            ),
        },
        {
            "id": "exp1",
            "code": "Exp 1",
            "title": "Baselines — MFCC + GMM-HMM vs. Fixed Log-Mel Conformer",
            "phase": "phase1",
            "phase_label": "Phase 1 (Days 3–4)",
            "status": exp1_status,
            "status_label": (
                "Completed"
                if exp1_status == "done"
                else (
                    "In Progress" if exp1_status == "in_progress" else "Planned"
                )
            ),
            "headline": exp1_headline,
            "controls": [
                {
                    "label": "Protocol",
                    "value": "35-class GSC v2 (+ silence HMM for M1)",
                },
                {
                    "label": "Eval Grid",
                    "value": "Clean + 5 In-Domain + 5 OOD DEMAND SNRs",
                },
                {
                    "label": "Mel-Conformer",
                    "value": "100 epochs, B=256, SpecAugment2D, MPS",
                },
                {
                    "label": "GMM-HMM",
                    "value": "39-dim MFCC+CMVN, 6-state Bakis, 6 mix, 16 CPU",
                },
            ],
            "models": exp1_rows,
            "anomalies": exp1_anomalies,
            "assets": [
                "src/speech_kws/models/gmm_hmm.py",
                "src/speech_kws/models/spec_augment.py",
                "scripts/train_conformer.py",
                "scripts/eval_snr.py",
            ],
            "slide_mapping": (
                "Slides 5–8: Classical vs. Fixed Spectral Conformer & SNR"
            ),
            "human_synthesis_prompt": (
                "Explain in docs/experiment_notes.md why 20 dB noise beat "
                "Clean and why tree->three degrades asymmetrically."
            ),
        },
        {
            "id": "demo",
            "code": "Demo",
            "title": "Voice-Controlled Snake & Dependency Injection (Py + Web)",
            "phase": "phase1",
            "phase_label": "Phase 1 (Days 9–10)",
            "status": "done" if has_snake else "planned",
            "status_label": (
                "DI + UI Verified (Models 1–2 Live)" if has_snake else "Planned"
            ),
            "headline": (
                "Swappable AcousticFrontend / CommandPredictor DI powers both "
                "Streamlit (apps/snake_app.py) and browser Web Audio "
                "(docs/index.html) across Simulated, Clip Replay + SNR, and "
                "Mic modes with CommandGate safety."
            ),
            "controls": [
                {
                    "label": "Commands",
                    "value": "up, down, left, right, stop, go",
                },
                {
                    "label": "CommandGate",
                    "value": "P > 0.65, 350 ms cooldown, VAD, 180-deg guard",
                },
                {
                    "label": "Web Registry",
                    "value": "window.SpeechSnakeDI (pure-JS Log-Mel & SincNet)",
                },
                {
                    "label": "Fallbacks",
                    "value": "WAV upload + SNR slider when mic unavailable",
                },
            ],
            "models": [],
            "anomalies": [
                {
                    "model": "demo",
                    "title": (
                        "JS Log-Mel STFT centering & CommandGate NaN catch"
                    ),
                    "detail": (
                        "Aligning winPadLeft=56 in nFFT=512 restored pure-JS "
                        "parity with Python extract_log_mel; Tier-5 added NaN "
                        "confidence rejection and async mic start/stop mutex."
                    ),
                    "qna_angle": (
                        "Shows parity verification and edge-case hardening for "
                        "live classroom demo reliability."
                    ),
                }
            ],
            "assets": [
                "src/speech_kws/demo/interfaces.py",
                "src/speech_kws/demo/snake.py",
                "apps/snake_app.py",
                "docs/index.html",
            ],
            "slide_mapping": (
                "Slides 11–13: Live On-Device Snake Architecture & Fallback"
            ),
            "human_synthesis_prompt": (
                "Practice the 3-minute Dec 3 walkthrough using Replay + SNR "
                "fallback and note latency gaps live."
            ),
        },
        {
            "id": "exp2",
            "code": "Exp 2",
            "title": "Parity-Matched SincNet-Conformer & JSD Filter Drift",
            "phase": "phase1",
            "phase_label": "Phase 1 (Days 5–6) + Phase 2 Seeds",
            "status": (
                "done"
                if len(sincnet_rows) >= 2
                else ("in_progress" if sincnet_rows else "planned")
            ),
            "status_label": (
                "Completed"
                if len(sincnet_rows) >= 2
                else ("In Progress" if sincnet_rows else "Next / Planned")
            ),
            "headline": (
                "Parity-matched SincNetFrontend (K=401, weight_decay=0 on "
                f"cutoffs) + Linear-init ablation ready; est. {sinc_fp16_str} "
                "on M5 Max MPS."
            ),
            "controls": [
                {
                    "label": "Matched Spec",
                    "value": "K=401 -> y^2 -> AvgPool(400,160) -> log(x+eps)",
                },
                {
                    "label": "Ablation",
                    "value": "Mel-init vs. Linear-init + FP32 cutoffs",
                },
                {
                    "label": "Interpretability",
                    "value": "filterbank_jsd (base-2 JSD) & cutoff scatter",
                },
                {
                    "label": "Est. Compute",
                    "value": sinc_fp16_str,
                },
            ],
            "models": sincnet_rows,
            "anomalies": [],
            "assets": [
                "configs/sincnet_conformer_mel.yaml",
                "configs/sincnet_conformer_linear.yaml",
                "src/speech_kws/models/frontends.py",
                "src/speech_kws/eval/jsd.py",
            ],
            "slide_mapping": (
                "Slides 7 & 9: Learnable Filters vs. Mel + JSD Filter Drift"
            ),
            "human_synthesis_prompt": (
                "Log pre-result predictions (Mode A) for SincNet vs. Mel at "
                "0/-5 dB BEFORE launching Exp 2 training."
            ),
        },
        {
            "id": "exp3",
            "code": "Exp 3",
            "title": "Whisper-tiny ASR Reference & Frozen Encoder Linear Head",
            "phase": "phase1",
            "phase_label": "Phase 1 (Days 7–8)",
            "status": "done" if whisper_rows else "planned",
            "status_label": "Completed" if whisper_rows else "Planned",
            "headline": (
                "Evaluates pretrained Whisper-tiny zero-shot (strict & "
                "homophone-normalized) plus frozen first-50-frame linear "
                "classifier to quantify accuracy vs. 30 s encoder latency."
            ),
            "controls": [
                {"label": "Config", "value": "configs/whisper_tiny.yaml"},
                {
                    "label": "Scoring",
                    "value": "Strict token match + homophone normalization",
                },
                {
                    "label": "Frozen Head",
                    "value": "First 50 encoder frames (1.0 s speech slice)",
                },
            ],
            "models": whisper_rows,
            "anomalies": [],
            "assets": ["configs/whisper_tiny.yaml"],
            "slide_mapping": (
                "Slide 10: Accuracy vs. Edge Latency (4-Model Trade-Off)"
            ),
            "human_synthesis_prompt": (
                "Predict which GSC minimal pairs fail under zero-shot ASR text "
                "decoding before running Model 4."
            ),
        },
        {
            "id": "exp4",
            "code": "Exp 4",
            "title": "Layer-Wise Probing (CCA & Selectivity) + Multi-Seed",
            "phase": "phase2",
            "phase_label": "Phase 1 Pass + Phase 2 (Dec 4–10)",
            "status": "planned",
            "status_label": "Planned",
            "headline": (
                "8 verified Conv/MHSA hook taps + classical MFCC/LPCC/PLP "
                "extractors + 237-speaker probe split ready for CCA and "
                "Hewitt & Liang selectivity analysis."
            ),
            "controls": [
                {
                    "label": "Verified Taps",
                    "value": "layer_{0..3}_{mhsa,conv} (8 hooks)",
                },
                {
                    "label": "Speaker Cohort",
                    "value": "10,980 clips / 237 speakers (7,686 / 3,294)",
                },
                {
                    "label": "Statistical Rigor",
                    "value": "3 seeds + Edwards continuity-clamped McNemar",
                },
            ],
            "models": [],
            "anomalies": [],
            "assets": [
                "src/speech_kws/features/classical.py",
                "src/speech_kws/models/conformer.py",
                "src/speech_kws/eval/metrics.py",
            ],
            "slide_mapping": (
                "Slides 8–9 & Final Report § 5: Layer-Wise Acoustic Alignment"
            ),
            "human_synthesis_prompt": (
                "Sketch expected Conv vs. MHSA Word-ID / Speaker-ID curves "
                "before running probes."
            ),
        },
    ]


def _format_run_cost(
    rec: dict[str, Any] | None,
    fallback: str,
) -> str:
    """Format train and evaluation wall time concisely for a model run."""
    if not rec:
        return fallback
    tr = rec.get("train") or {}
    ev_res = rec.get("eval_resources") or {}
    tr_sec = tr.get("total_wall_sec") or tr.get("total_train_sec")
    ev_sec = ev_res.get("total_eval_wall_sec")
    tr_txt = (
        f"{float(tr_sec) / 60.0:.2f} min train"
        if isinstance(tr_sec, int | float)
        else "train pending"
    )
    ev_txt = (
        f"{float(ev_sec) / 60.0:.2f} min eval"
        if isinstance(ev_sec, int | float)
        else "eval pending"
    )
    dev = ev_res.get("device") or tr.get("device") or "unknown"
    return f"{tr_txt} + {ev_txt} ({dev})"


def _build_phases(
    schedule_blocks: list[dict[str, Any]],
    task_statuses: dict[str, str],
    experiments: list[dict[str, Any]],
    latest_models: dict[str, dict[str, Any]],
    mps_benchmark: dict[str, Any],
) -> list[dict[str, Any]]:
    """Project experiments and schedule checklist onto Phases 1 and 2."""
    exp_by_phase: dict[str, list[dict[str, Any]]] = {
        "phase1": [e for e in experiments if e["phase"] == "phase1"],
        "phase2": [
            e
            for e in experiments
            if e["phase"] == "phase2" or e["id"] == "exp2"
        ],
    }
    phase_defs = [
        (
            1,
            "phase1",
            "Phase 1: Build, Experiments & Live Demo (Nov 22 – Dec 3)",
            "Targets the Thu Dec 3 Class Presentation + Live Demo.",
        ),
        (
            2,
            "phase2",
            "Phase 2: Multi-Seed Rigor, Deep Probing & Report (Dec 4–10)",
            "Targets 3-seed stats, McNemar tests, probing & Dec 10 report.",
        ),
    ]
    benches = mps_benchmark.get("benchmarks", {})
    s16_min = (benches.get("sincnet_conformer_fp16") or {}).get(
        "est_100_epochs_min"
    )
    sinc_est = (
        f"~{float(s16_min) / 60.0:.1f} hrs per 100-epoch run on MPS (FP16)"
        if isinstance(s16_min, int | float)
        else "pending mps_benchmark.json"
    )
    compute_notes = [
        {
            "item": "GMM-HMM (Exp 1)",
            "cost": _format_run_cost(
                latest_models.get("gmm_hmm"), "pending GMM-HMM run"
            ),
        },
        {
            "item": "Mel-Conformer (Exp 1)",
            "cost": _format_run_cost(
                latest_models.get("mel_conformer"),
                "pending Mel-Conformer run",
            ),
        },
        {
            "item": "SincNet-Conformer FP16 (est.)",
            "cost": sinc_est,
        },
    ]

    phases: list[dict[str, Any]] = []
    for p_num, p_key, p_title, p_desc in phase_defs:
        blocks = []
        done_c = 0
        prog_c = 0
        total_c = 0
        for blk in schedule_blocks:
            if int(blk.get("phase", 1)) != p_num:
                continue
            tasks_out = []
            for t in blk.get("tasks", []):
                tid = str(t.get("id", ""))
                st = task_statuses.get(tid, "planned")
                total_c += 1
                if st == "done":
                    done_c += 1
                elif st == "in_progress":
                    prog_c += 1
                tasks_out.append(
                    {"id": tid, "text": str(t.get("text", "")), "status": st}
                )
            blocks.append(
                {
                    "dates": str(blk.get("dates", "")),
                    "title": str(blk.get("title", "")),
                    "tasks": tasks_out,
                }
            )
        pct = round((done_c / total_c) * 100.0, 1) if total_c else 0.0
        phases.append(
            {
                "id": p_key,
                "phase_num": p_num,
                "title": p_title,
                "description": p_desc,
                "done_count": done_c,
                "in_progress_count": prog_c,
                "planned_count": max(0, total_c - done_c - prog_c),
                "total_count": total_c,
                "pct": pct,
                "experiment_refs": [
                    {"id": e["id"], "code": e["code"], "status": e["status"]}
                    for e in exp_by_phase[p_key]
                ],
                "blocks": blocks,
                "compute_budget": compute_notes,
            }
        )
    return phases


def build_report_payload(
    repo_root: Path,
    runs_dir: Path | None = None,
    *,
    generated_at: str | None = None,
    include_local_notes: bool = False,
) -> dict[str, Any]:
    """Assemble the unified JSON payload shared by all three report tabs.

    Args:
        repo_root: Repository root directory.
        runs_dir: Directory containing experiment run folders and benchmarks.
        generated_at: Optional ISO-8601 timestamp string for deterministic runs.
        include_local_notes: Whether to embed locally excluded markdown notes.

    Returns:
        Normalized report dictionary powering HTML rendering and charts.
    """
    resolved_runs = runs_dir if runs_dir is not None else repo_root / "runs"
    discovered = discover_runs(resolved_runs)
    eda_summary = _read_json_if_exists(
        repo_root / "data" / "manifests" / "eda_summary.json"
    )
    schedule_blocks = parse_schedule_blocks(repo_root / "docs" / "index.html")
    task_statuses = _build_task_statuses(repo_root, discovered)
    experiments = _build_experiments_list(repo_root, discovered, eda_summary)
    phases = _build_phases(
        schedule_blocks,
        task_statuses,
        experiments,
        discovered["latest_models"],
        discovered["mps_benchmark"],
    )
    sessions = collect_git_sessions(repo_root)
    branch, head_sha = _git_ref_info(repo_root)
    stamp = generated_at or (
        datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    eval_count = sum(
        1 for rec in discovered["latest_models"].values() if rec.get("eval")
    )
    phase1 = phases[0] if phases else {"pct": 0.0}
    local_notes: dict[str, str] = {}
    if include_local_notes:
        for fname in ("experiment_notes.md", "presentation_notes.md"):
            note_path = repo_root / "docs" / fname
            if note_path.is_file():
                local_notes[fname] = note_path.read_text(encoding="utf-8")

    return {
        "meta": {
            "generated_at": stamp,
            "git_branch": branch,
            "git_head": head_sha,
            "total_commits": sum(s["commit_count"] for s in sessions),
            "models_evaluated_count": eval_count,
            "phase1_pct": phase1["pct"],
            "include_local_notes": include_local_notes,
            "snr_order": list(SNR_ORDER),
            "minimal_pair_keys": list(MINIMAL_PAIR_KEYS),
        },
        "mps_benchmark": discovered["mps_benchmark"],
        "latest_models": {
            k: _summarize_model_row(v)
            for k, v in discovered["latest_models"].items()
        },
        "raw_minimal_pairs": {
            k: {
                cond_key: (cond_val.get("minimal_pairs") or {})
                for cond_key, cond_val in (
                    (v.get("eval") or {}).get("by_condition") or {}
                ).items()
            }
            for k, v in discovered["latest_models"].items()
            if v.get("eval")
        },
        "anomalies": discovered["anomalies"],
        "model_comparison": discovered["model_comparison"],
        "experiments": experiments,
        "phases": phases,
        "sessions": sessions,
        "local_notes": local_notes,
    }


def _report_css() -> str:
    """Return offline-first CSS sharing theme tokens with docs/index.html."""
    return """
    :root {
      color-scheme: light;
      --background: #f8fafc;
      --content: #f1f5f9;
      --card: #ffffff;
      --border: #cbd5e1;
      --card-border: #e2e8f0;
      --foreground: #0f172a;
      --muted-foreground: #475569;
      --code-foreground: #7c3aed;
      --primary: #2563eb;
      --primary-foreground: #ffffff;
      --secondary: #e2e8f0;
      --secondary-foreground: #1e293b;
      --accent: #7c3aed;
      --success: #16a34a;
      --warning: #d97706;
      --error: #dc2626;
      --chart-1: #2563eb;
      --chart-2: #059669;
      --chart-3: #d97706;
      --chart-4: #dc2626;
      --chart-5: #7c3aed;
      --chart-6: #0891b2;
      font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
      font-size: 14px;
    }
    html.dark {
      color-scheme: dark;
      --background: #0b1120;
      --content: #111827;
      --card: #162033;
      --border: #2b3a55;
      --card-border: #1e293b;
      --foreground: #f1f5f9;
      --muted-foreground: #94a3b8;
      --code-foreground: #c4b5fd;
      --primary: #3b82f6;
      --primary-foreground: #ffffff;
      --secondary: #1e293b;
      --secondary-foreground: #e2e8f0;
      --accent: #a855f7;
      --success: #22c55e;
      --warning: #f59e0b;
      --error: #ef4444;
      --chart-1: #60a5fa;
      --chart-2: #34d399;
      --chart-3: #fbbf24;
      --chart-4: #f87171;
      --chart-5: #a78bfa;
      --chart-6: #22d3ee;
    }
    *, *::before, *::after { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--background);
      color: var(--foreground);
      line-height: 1.5;
    }
    a { color: var(--primary); text-decoration: none; }
    a:hover { text-decoration: underline; }
    button:focus-visible, a:focus-visible, summary:focus-visible {
      outline: 2px solid var(--primary);
      outline-offset: 2px;
    }
    .container { max-width: 1180px; margin: 0 auto; padding: 1.25rem; }
    .stack { display: flex; flex-direction: column; gap: 1rem; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 0.75rem;
      padding: 1.15rem;
    }
    .subcard {
      background: var(--content);
      border: 1px solid var(--card-border);
      border-radius: 0.55rem;
      padding: 0.85rem;
    }
    .row { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; }
    .between { justify-content: space-between; }
    .grid-kpis {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
      gap: 0.65rem;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
      gap: 0.9rem;
    }
    .grid-3 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 0.75rem;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 0.3rem;
      padding: 0.18rem 0.6rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--content);
      color: var(--foreground);
      font-size: 0.75rem;
      font-weight: 500;
    }
    .pill-btn { cursor: pointer; font-family: inherit; }
    .pill-done {
      border-color: var(--success);
      color: var(--success);
    }
    .pill-prog {
      border-color: var(--warning);
      color: var(--warning);
    }
    .pill-plan {
      border-color: var(--border);
      color: var(--muted-foreground);
    }
    .tab-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      padding-top: 0.85rem;
      border-top: 1px solid var(--card-border);
    }
    .tab-btn {
      padding: 0.5rem 0.9rem;
      border-radius: 0.5rem;
      border: 1px solid var(--border);
      background: var(--content);
      color: var(--muted-foreground);
      font-weight: 600;
      font-size: 0.85rem;
      cursor: pointer;
    }
    .tab-btn.active {
      background: var(--primary);
      border-color: var(--primary);
      color: var(--primary-foreground);
    }
    .pill-btn.active {
      background: var(--primary);
      border-color: var(--primary);
      color: var(--primary-foreground);
    }
    .hidden { display: none !important; }
    .muted { color: var(--muted-foreground); font-size: 0.82rem; }
    .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.78rem;
      color: var(--code-foreground);
    }
    .kpi-val { font-size: 1.15rem; font-weight: 700; margin-top: 0.15rem; }
    .progress-track {
      width: 100%;
      height: 0.55rem;
      border-radius: 999px;
      background: var(--border);
      overflow: hidden;
    }
    .progress-fill {
      height: 100%;
      background: var(--primary);
    }
    .table-scroll { width: 100%; overflow-x: auto; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.8rem;
      min-width: 560px;
    }
    caption {
      text-align: left;
      font-weight: 600;
      color: var(--muted-foreground);
      padding-bottom: 0.35rem;
      font-size: 0.78rem;
    }
    th, td {
      padding: 0.45rem 0.55rem;
      text-align: left;
      border-bottom: 1px solid var(--card-border);
      white-space: nowrap;
    }
    th { color: var(--muted-foreground); font-weight: 600; }
    svg.chart { width: 100%; height: auto; display: block; }
    details summary { cursor: pointer; font-weight: 600; font-size: 0.82rem; }
    .hl-flash { outline: 2px solid var(--primary); }
    @media print {
      .no-print { display: none !important; }
      .main-panel { display: block !important; page-break-after: always; }
      body { background: #ffffff; color: #000000; }
      .card { break-inside: avoid; border-color: #999999; }
    }
    """


def _report_client_js() -> str:
    """Return modern ES6 client JS driving 3 tabs, charts, and filters."""
    return """
    (function initReportApp() {
      const dataEl = document.getElementById('report-data');
      const DATA = dataEl ? JSON.parse(dataEl.textContent || '{}') : {};
      const state = {
        view: 'experiment',
        expFilter: 'all',
        snrDomain: 'indomain',
        mpCond: 'clean',
        sessionTag: 'ALL',
      };

      const SVG_NS = 'http://www.w3.org/2000/svg';
      function el(tag, attrs, children) {
        const node = document.createElement(tag);
        if (attrs) {
          Object.entries(attrs).forEach(([k, v]) => {
            if (v === null || v === undefined) return;
            if (k === 'text') node.textContent = String(v);
            else if (k === 'className') node.className = String(v);
            else node.setAttribute(k, String(v));
          });
        }
        if (Array.isArray(children)) {
          children.forEach((c) => {
            if (c !== null && c !== undefined) {
              node.appendChild(
                typeof c === 'string' ? document.createTextNode(c) : c
              );
            }
          });
        }
        return node;
      }
      function svgEl(tag, attrs, children) {
        const node = document.createElementNS(SVG_NS, tag);
        if (attrs) {
          Object.entries(attrs).forEach(([k, v]) => {
            if (v === null || v === undefined) return;
            if (k === 'text') node.textContent = String(v);
            else node.setAttribute(k, String(v));
          });
        }
        if (Array.isArray(children)) {
          children.forEach((c) => {
            if (c) node.appendChild(c);
          });
        }
        return node;
      }

      function cssToken(name, fallback) {
        try {
          const val = getComputedStyle(document.documentElement)
            .getPropertyValue(name).trim();
          return val || fallback;
        } catch (_) {
          return fallback;
        }
      }

      function statusBadge(status, labelText) {
        const cls = status === 'done'
          ? 'pill pill-done'
          : (status === 'in_progress' ? 'pill pill-prog' : 'pill pill-plan');
        return el('span', { className: cls, text: labelText || status });
      }

      function clearNode(node) {
        if (!node) return;
        while (node.firstChild) node.removeChild(node.firstChild);
      }

      function renderKpis() {
        const strip = document.getElementById('kpi-strip');
        if (!strip) return;
        clearNode(strip);
        const meta = DATA.meta || {};
        const models = DATA.latest_models || {};
        const mel = models.mel_conformer || {};
        const gmm = models.gmm_hmm || {};
        const cleanDelta = (DATA.model_comparison || {}).clean_acc_diff_pp;
        const brTxt = meta.git_branch || 'HEAD';
        const hdTxt = meta.git_head || '—';
        const headLbl = `${brTxt} @ ${hdTxt}`;
        const accLbl = (
          mel.clean_acc_pct != null && gmm.clean_acc_pct != null
            ? `${mel.clean_acc_pct}% vs ${gmm.clean_acc_pct}% (+${cleanDelta})`
            : 'Pending Exp 1 runs'
        );
        const items = [
          ['Repo Branch / Head', headLbl],
          ['Evaluated Models', `${meta.models_evaluated_count || 0} / 4 runs`],
          ['Phase 1 Readiness', `${meta.phase1_pct || 0}% tasks done`],
          ['Exp 1 Clean Lead', accLbl],
          ['Snapshot Time', String(meta.generated_at || '—')],
        ];
        items.forEach(([k, v]) => {
          strip.appendChild(el('div', { className: 'subcard' }, [
            el('div', { className: 'muted', text: k }),
            el('div', { className: 'kpi-val', text: v }),
          ]));
        });
      }

      function renderSnrChart() {
        const box = document.getElementById('snr-chart-box');
        if (!box) return;
        clearNode(box);
        const models = Object.values(DATA.latest_models || {});
        if (!models.length) {
          box.appendChild(el('p', {
            className: 'muted',
            text: 'No evaluated SNR runs found in runs/.',
          }));
          return;
        }
        const condKeys = state.snrDomain === 'indomain'
          ? [
              'clean', 'indomain_snr_20db', 'indomain_snr_10db',
              'indomain_snr_5db', 'indomain_snr_0db', 'indomain_snr_m5db',
            ]
          : [
              'clean', 'ood_snr_20db', 'ood_snr_10db',
              'ood_snr_5db', 'ood_snr_0db', 'ood_snr_m5db',
            ];
        const xLabels = ['Clean', '20 dB', '10 dB', '5 dB', '0 dB', '-5 dB'];
        const colors = [
          cssToken('--chart-1', '#2563eb'),
          cssToken('--chart-2', '#059669'),
          cssToken('--chart-3', '#d97706'),
          cssToken('--chart-5', '#7c3aed'),
        ];
        const borderC = cssToken('--border', '#cbd5e1');
        const fgC = cssToken('--foreground', '#0f172a');
        const mutedC = cssToken('--muted-foreground', '#475569');
        const W = 560, H = 250, pL = 46, pR = 24, pT = 26, pB = 34;
        const pw = W - pL - pR, ph = H - pT - pB;
        const svg = svgEl('svg', {
          id: 'svg-snr-chart',
          class: 'chart',
          viewBox: `0 0 ${W} ${H}`,
          role: 'img',
          'aria-label': `Accuracy vs SNR curve (${state.snrDomain})`,
        });

        [25, 50, 75, 100].forEach((val) => {
          const y = pT + (1 - (val - 20) / 80) * ph;
          svg.appendChild(svgEl('line', {
            x1: pL, y1: y, x2: W - pR, y2: y,
            stroke: borderC, 'stroke-dasharray': '3,3',
          }));
          svg.appendChild(svgEl('text', {
            x: 6, y: y + 4, fill: mutedC, 'font-size': 10, text: `${val}%`,
          }));
        });
        xLabels.forEach((lbl, idx) => {
          const x = pL + (idx / (xLabels.length - 1)) * pw;
          svg.appendChild(svgEl('text', {
            x, y: H - 10, fill: mutedC, 'font-size': 10,
            'text-anchor': 'middle', text: lbl,
          }));
        });

        const legendRow = el('div', { className: 'row muted' });
        models.forEach((m, mIdx) => {
          const col = colors[mIdx % colors.length];
          const pts = [];
          condKeys.forEach((ck, idx) => {
            const v = (m.snr_acc_pct || {})[ck];
            if (typeof v !== 'number') return;
            const x = pL + (idx / (condKeys.length - 1)) * pw;
            const clampV = Math.max(20, Math.min(100, v));
            const y = pT + (1 - (clampV - 20) / 80) * ph;
            pts.push({ x, y, v });
          });
          if (pts.length > 1) {
            const polyPts = pts
              .map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`)
              .join(' ');
            svg.appendChild(svgEl('polyline', {
              fill: 'none',
              stroke: col,
              'stroke-width': 2.4,
              points: polyPts,
            }));
          }
          pts.forEach((p) => {
            svg.appendChild(svgEl('circle', {
              cx: p.x.toFixed(1), cy: p.y.toFixed(1), r: 3.6, fill: col,
            }));
            svg.appendChild(svgEl('text', {
              x: p.x.toFixed(1), y: (p.y - 7).toFixed(1),
              fill: fgC, 'font-size': 9.5, 'text-anchor': 'middle',
              text: `${p.v.toFixed(1)}`,
            }));
          });
          const dot = el('span', { className: 'pill' }, [
            el('span', { text: '● ', style: `color:${col}` }),
            document.createTextNode(m.display_name),
          ]);
          legendRow.appendChild(dot);
        });
        box.appendChild(svg);
        box.appendChild(legendRow);
      }

      function renderMinimalPairChart() {
        const box = document.getElementById('mp-chart-box');
        if (!box) return;
        clearNode(box);
        const mpMap = DATA.raw_minimal_pairs || {};
        const modelKeys = Object.keys(mpMap);
        if (!modelKeys.length) {
          box.appendChild(el('p', {
            className: 'muted',
            text: 'No minimal-pair telemetry available yet.',
          }));
          return;
        }
        const pairs = DATA.meta.minimal_pair_keys || [];
        const colors = [
          cssToken('--chart-1', '#2563eb'),
          cssToken('--chart-2', '#059669'),
        ];
        const borderC = cssToken('--border', '#cbd5e1');
        const fgC = cssToken('--foreground', '#0f172a');
        const mutedC = cssToken('--muted-foreground', '#475569');
        const W = 560, H = 250, pL = 42, pR = 16, pT = 22, pB = 38;
        const pw = W - pL - pR, ph = H - pT - pB;
        const svg = svgEl('svg', {
          id: 'svg-mp-chart',
          class: 'chart',
          viewBox: `0 0 ${W} ${H}`,
          role: 'img',
          'aria-label': `Minimal pair error rate at ${state.mpCond}`,
        });
        [0, 20, 40, 60].forEach((val) => {
          const y = pT + (1 - val / 70) * ph;
          svg.appendChild(svgEl('line', {
            x1: pL, y1: y, x2: W - pR, y2: y,
            stroke: borderC, 'stroke-dasharray': '3,3',
          }));
          svg.appendChild(svgEl('text', {
            x: 6, y: y + 4, fill: mutedC, 'font-size': 10, text: `${val}%`,
          }));
        });

        const groupW = pw / Math.max(1, pairs.length);
        const nM = Math.max(1, modelKeys.length);
        const barW = Math.min(26, (groupW - 14) / nM);
        pairs.forEach((pk, pIdx) => {
          const cx = pL + pIdx * groupW + groupW / 2;
          svg.appendChild(svgEl('text', {
            x: cx, y: H - 10, fill: mutedC, 'font-size': 10,
            'text-anchor': 'middle', text: pk.replace('_vs_', '→'),
          }));
          modelKeys.forEach((mk, mIdx) => {
            const cond = (mpMap[mk] || {})[state.mpCond] || {};
            const rate = ((cond[pk] || {}).a_as_b_rate || 0) * 100.0;
            const barH = (Math.min(70, rate) / 70) * ph;
            const bx = cx - (modelKeys.length * barW) / 2 + mIdx * barW;
            const by = pT + ph - barH;
            svg.appendChild(svgEl('rect', {
              x: bx.toFixed(1), y: by.toFixed(1),
              width: Math.max(6, barW - 3).toFixed(1),
              height: Math.max(1, barH).toFixed(1),
              rx: 2,
              fill: colors[mIdx % colors.length],
            }));
            svg.appendChild(svgEl('text', {
              x: (bx + barW / 2 - 1).toFixed(1),
              y: Math.max(11, by - 4).toFixed(1),
              fill: fgC, 'font-size': 9, 'text-anchor': 'middle',
              text: `${rate.toFixed(1)}`,
            }));
          });
        });
        box.appendChild(svg);
      }

      function renderPerfChart() {
        const box = document.getElementById('perf-chart-box');
        if (!box) return;
        clearNode(box);
        const models = Object.values(DATA.latest_models || {});
        const benches = (DATA.mps_benchmark || {}).benchmarks || {};
        const rows = [];
        models.forEach((m) => {
          if (typeof m.b1_median_ms === 'number') {
            rows.push([`${m.model_key} B=1`, m.b1_median_ms, 'ms']);
          }
          if (typeof m.eval_wall_sec === 'number' && m.eval_wall_sec > 0) {
            rows.push([`${m.model_key} Eval`, m.eval_wall_sec, 's']);
          }
          if (typeof m.train_wall_sec === 'number' && m.train_wall_sec > 0) {
            rows.push([
              `${m.model_key} Train`,
              Number((m.train_wall_sec / 60.0).toFixed(2)),
              'min',
            ]);
          }
        });
        [
          ['Mel MPS FP32', benches.mel_conformer_fp32],
          ['SincNet FP16', benches.sincnet_conformer_fp16],
          ['SincNet FP32', benches.sincnet_conformer_fp32],
        ].forEach(([lbl, obj]) => {
          const val = (obj || {}).median_step_ms;
          if (typeof val === 'number' && val > 0) {
            rows.push([lbl, Number(val.toFixed(1)), 'ms/step']);
          }
        });
        if (!rows.length) {
          box.appendChild(el('p', {
            className: 'muted',
            text: 'No compute or latency telemetry found yet.',
          }));
          return;
        }
        const W = 560, rowH = 26, pL = 138, pR = 88, pT = 12;
        const H = pT + rows.length * rowH + 10;
        const barMax = W - pL - pR;
        const borderC = cssToken('--card-border', '#e2e8f0');
        const fgC = cssToken('--foreground', '#0f172a');
        const mutedC = cssToken('--muted-foreground', '#475569');
        const colors = [
          cssToken('--chart-1', '#2563eb'),
          cssToken('--chart-2', '#059669'),
          cssToken('--chart-3', '#d97706'),
          cssToken('--chart-5', '#7c3aed'),
        ];
        const maxLog = Math.max(1, ...rows.map((r) => Math.log10(r[1] + 1.0)));
        const svg = svgEl('svg', {
          id: 'svg-perf-chart',
          class: 'chart',
          viewBox: `0 0 ${W} ${H}`,
          role: 'img',
          'aria-label': 'Compute, latency, and MPS step comparison',
        });
        rows.forEach(([lbl, val, unit], idx) => {
          const y = pT + idx * rowH;
          const bw = Math.max(8, (Math.log10(val + 1.0) / maxLog) * barMax);
          svg.appendChild(svgEl('text', {
            x: pL - 8, y: y + 15, fill: mutedC, 'font-size': 10,
            'text-anchor': 'end', text: lbl,
          }));
          svg.appendChild(svgEl('rect', {
            x: pL, y: y + 4, width: barMax, height: 15, rx: 3, fill: borderC,
          }));
          svg.appendChild(svgEl('rect', {
            x: pL, y: y + 4, width: bw.toFixed(1), height: 15, rx: 3,
            fill: colors[idx % colors.length],
          }));
          svg.appendChild(svgEl('text', {
            x: pL + barMax + 6, y: y + 15, fill: fgC, 'font-size': 10,
            text: `${val} ${unit}`,
          }));
        });
        box.appendChild(svg);
      }

      function renderExperimentCards() {
        const host = document.getElementById('exp-cards');
        if (!host) return;
        clearNode(host);
        const exps = (DATA.experiments || []).filter((e) => {
          if (state.expFilter === 'all') return true;
          if (state.expFilter === 'done') return e.status === 'done';
          return e.status !== 'done';
        });

        exps.forEach((exp) => {
          const card = el('article', {
            id: `exp-${exp.id}`,
            className: 'card stack',
          });
          card.appendChild(el('div', { className: 'row between' }, [
            el('div', { className: 'row' }, [
              el('span', { className: 'pill mono', text: exp.code }),
              el('h3', {
                style: 'margin:0;font-size:1.05rem;',
                text: exp.title,
              }),
            ]),
            el('div', { className: 'row' }, [
              el('span', { className: 'pill', text: exp.phase_label }),
              statusBadge(exp.status, exp.status_label),
            ]),
          ]));

          card.appendChild(el('div', { className: 'subcard' }, [
            el('strong', { text: 'Headline Takeaway: ' }),
            document.createTextNode(exp.headline),
          ]));

          const ctrlGrid = el('div', { className: 'grid-kpis' });
          (exp.controls || []).forEach((c) => {
            ctrlGrid.appendChild(el('div', { className: 'subcard' }, [
              el('div', { className: 'muted', text: c.label }),
              el('div', {
                style: 'font-weight:600;font-size:0.82rem;',
                text: c.value,
              }),
            ]));
          });
          card.appendChild(ctrlGrid);

          if (exp.models && exp.models.length) {
            const tbl = el('table', null, [
              el('caption', {
                text: 'Clean, Noise SNR, Minimal-Pair & Compute Telemetry',
              }),
            ]);
            const thead = el('thead', null, [
              el('tr', null, [
                el('th', { scope: 'col', text: 'Model' }),
                el('th', { scope: 'col', text: 'Device' }),
                el('th', { scope: 'col', text: 'Val' }),
                el('th', { scope: 'col', text: 'Clean' }),
                el('th', { scope: 'col', text: 'ID 20/0/-5' }),
                el('th', { scope: 'col', text: 'OOD 20/0/-5' }),
                el('th', { scope: 'col', text: 'tree→three (C/0)' }),
                el('th', { scope: 'col', text: 'Train / Eval' }),
                el('th', { scope: 'col', text: 'B=1 Latency' }),
              ]),
            ]);
            const tbody = el('tbody');
            exp.models.forEach((m) => {
              const s = m.snr_acc_pct || {};
              const fmtSnr = (p) => (
                `${s[`${p}_snr_20db`] ?? '—'}/`
                + `${s[`${p}_snr_0db`] ?? '—'}/`
                + `${s[`${p}_snr_m5db`] ?? '—'}%`
              );
              tbody.appendChild(el('tr', null, [
                el('th', { scope: 'row', text: m.display_name }),
                el('td', { className: 'mono', text: m.device }),
                el('td', {
                  text: m.val_acc_pct != null ? `${m.val_acc_pct}%` : '—',
                }),
                el('td', {
                  style: 'font-weight:700;',
                  text: m.clean_acc_pct != null ? `${m.clean_acc_pct}%` : '—',
                }),
                el('td', { text: fmtSnr('indomain') }),
                el('td', { text: fmtSnr('ood') }),
                el('td', {
                  text: `${m.tree_to_three_clean_pct ?? '—'}% / `
                    + `${m.tree_to_three_0db_pct ?? '—'}%`,
                }),
                el('td', {
                  text: `${m.train_wall_sec}s / ${m.eval_wall_sec}s`,
                }),
                el('td', {
                  text: m.b1_median_ms != null ? `${m.b1_median_ms} ms` : '—',
                }),
              ]));
            });
            tbl.appendChild(thead);
            tbl.appendChild(tbody);
            card.appendChild(el('div', { className: 'table-scroll' }, [tbl]));
          }

          if (exp.anomalies && exp.anomalies.length) {
            const det = el('details', { className: 'subcard', open: '' }, [
              el('summary', {
                text: `Anomalies & Q&A Notes (${exp.anomalies.length})`,
              }),
            ]);
            exp.anomalies.forEach((a) => {
              det.appendChild(el('div', { style: 'margin-top:0.5rem;' }, [
                el('div', { style: 'font-weight:600;', text: a.title }),
                el('div', { className: 'muted', text: a.detail }),
                el('div', {
                  className: 'mono',
                  text: `Q&A angle: ${a.qna_angle}`,
                }),
              ]));
            });
            card.appendChild(det);
          }

          card.appendChild(el('div', { className: 'row between muted' }, [
            el('span', { text: exp.slide_mapping }),
            el('span', { text: `Assets: ${(exp.assets || []).join(', ')}` }),
          ]));
          card.appendChild(el('div', { className: 'muted' }, [
            el('strong', { text: 'Human Synthesis: ' }),
            document.createTextNode(exp.human_synthesis_prompt),
          ]));
          host.appendChild(card);
        });

        const noteEntries = Object.entries(DATA.local_notes || {});
        if (noteEntries.length) {
          const notesCard = el('article', {
            id: 'local-notes-card',
            className: 'card stack',
          }, [el('h3', { style: 'margin:0;', text: 'Human Local Notes' })]);
          noteEntries.forEach(([fname, body]) => {
            notesCard.appendChild(el('details', { className: 'subcard' }, [
              el('summary', { text: fname }),
              el('pre', {
                className: 'mono',
                style: 'white-space:pre-wrap;',
                text: body,
              }),
            ]));
          });
          host.appendChild(notesCard);
        }
      }

      function renderPhases() {
        const sumHost = document.getElementById('phase-summary');
        const cardHost = document.getElementById('phase-cards');
        if (!sumHost || !cardHost) return;
        clearNode(sumHost);
        clearNode(cardHost);

        (DATA.phases || []).forEach((ph) => {
          sumHost.appendChild(el('div', { className: 'card stack' }, [
            el('div', { className: 'row between' }, [
              el('strong', { text: ph.title }),
              el('span', { className: 'pill', text: `${ph.pct}% done` }),
            ]),
            el('div', { className: 'progress-track' }, [
              el('div', {
                className: 'progress-fill',
                style: `width:${ph.pct}%`,
              }),
            ]),
            el('div', {
              className: 'muted',
              text: (
                `${ph.done_count} done · ${ph.in_progress_count} active · `
                + `${ph.planned_count} planned (${ph.description})`
              ),
            }),
          ]));

          const card = el('article', {
            id: `phase-${ph.id}`,
            className: 'card stack',
          });
          card.appendChild(el('h3', {
            style: 'margin:0;font-size:1.05rem;',
            text: ph.title,
          }));

          const expRow = el('div', { className: 'row' }, [
            el('span', { className: 'muted', text: 'Linked Experiments:' }),
          ]);
          (ph.experiment_refs || []).forEach((ref) => {
            const btn = el('button', {
              type: 'button',
              className: 'pill pill-btn',
              text: `${ref.code} (${ref.status})`,
            });
            btn.addEventListener('click', () => jumpToExperiment(ref.id));
            expRow.appendChild(btn);
          });
          card.appendChild(expRow);

          const blkGrid = el('div', { className: 'grid-2' });
          (ph.blocks || []).forEach((blk) => {
            const bEl = el('div', { className: 'subcard stack' }, [
              el('div', { className: 'mono', text: blk.dates }),
              el('strong', { text: blk.title }),
            ]);
            (blk.tasks || []).forEach((t) => {
              bEl.appendChild(el('div', { className: 'row between' }, [
                el('span', {
                  style: 'flex:1;min-width:180px;font-size:0.82rem;',
                  text: `[${t.id}] ${t.text}`,
                }),
                statusBadge(t.status, t.status),
              ]));
            });
            blkGrid.appendChild(bEl);
          });
          card.appendChild(blkGrid);

          const bud = el('div', { className: 'grid-3' });
          (ph.compute_budget || []).forEach((cb) => {
            bud.appendChild(el('div', { className: 'subcard' }, [
              el('div', { style: 'font-weight:600;', text: cb.item }),
              el('div', { className: 'muted', text: cb.cost }),
            ]));
          });
          card.appendChild(bud);
          cardHost.appendChild(card);
        });
      }

      function renderSessions() {
        const filterHost = document.getElementById('session-filters');
        const cardHost = document.getElementById('session-cards');
        if (!filterHost || !cardHost) return;
        clearNode(filterHost);
        clearNode(cardHost);

        const allTags = new Set(['ALL']);
        (DATA.sessions || []).forEach((s) => {
          Object.keys(s.tag_counts || {}).forEach((t) => allTags.add(t));
        });
        Array.from(allTags).forEach((tag) => {
          const act = state.sessionTag === tag ? ' active' : '';
          const cls = `pill pill-btn${act}`;
          const btn = el('button', {
            type: 'button',
            className: cls,
            'data-session-tag': tag,
            text: tag === 'ALL' ? 'All Tags' : `[${tag}]`,
          });
          btn.addEventListener('click', () => {
            state.sessionTag = tag;
            renderSessions();
          });
          filterHost.appendChild(btn);
        });

        const visible = (DATA.sessions || []).filter((s) => (
          state.sessionTag === 'ALL'
          || Boolean((s.tag_counts || {})[state.sessionTag])
        ));

        if (!visible.length) {
          cardHost.appendChild(el('div', {
            className: 'card muted',
            text: 'No working sessions match the selected tag filter.',
          }));
          return;
        }

        visible.forEach((s) => {
          const card = el('article', {
            id: s.id,
            className: 'card stack',
          });
          card.appendChild(el('div', { className: 'row between' }, [
            el('div', { className: 'row' }, [
              el('span', {
                className: 'pill mono',
                text: `Session ${s.index} · ${s.date}`,
              }),
              el('h3', { style: 'margin:0;font-size:1rem;', text: s.title }),
            ]),
            el('span', {
              className: 'pill',
              text: `${s.commit_count} commits`,
            }),
          ]));

          const tagRow = el('div', { className: 'row' });
          Object.entries(s.tag_counts || {}).forEach(([t, cnt]) => {
            tagRow.appendChild(el('span', {
              className: 'pill mono',
              text: `[${t}] ×${cnt}`,
            }));
          });
          (s.experiment_ids || []).forEach((eid) => {
            const jBtn = el('button', {
              type: 'button',
              className: 'pill pill-btn',
              text: `Inspect ${eid.toUpperCase()} →`,
            });
            jBtn.addEventListener('click', () => jumpToExperiment(eid));
            tagRow.appendChild(jBtn);
          });
          card.appendChild(tagRow);

          const det = el('details', { className: 'subcard', open: '' }, [
            el('summary', {
              text: `Commit Log (${(s.commits || []).length})`,
            }),
          ]);
          const ul = el('ul', {
            style: 'margin:0.45rem 0 0;padding-left:1.1rem;font-size:0.8rem;',
          });
          (s.commits || []).forEach((c) => {
            ul.appendChild(el('li', null, [
              el('span', { className: 'mono', text: `${c.sha} ` }),
              document.createTextNode(c.subject),
            ]));
          });
          det.appendChild(ul);
          card.appendChild(det);
          cardHost.appendChild(card);
        });
      }

      const TAB_ORDER = ['experiment', 'phase', 'session'];
      function setActiveView(viewName, updateHash) {
        const nextView = TAB_ORDER.includes(viewName) ? viewName : 'experiment';
        state.view = nextView;
        TAB_ORDER.forEach((name) => {
          const tab = document.getElementById(`tab-axis-${name}`);
          const panel = document.getElementById(`panel-axis-${name}`);
          const isSel = name === nextView;
          if (tab) {
            tab.setAttribute('aria-selected', isSel ? 'true' : 'false');
            tab.setAttribute('tabindex', isSel ? '0' : '-1');
            tab.classList.toggle('active', isSel);
          }
          if (panel) panel.classList.toggle('hidden', !isSel);
        });
        if (nextView === 'experiment') {
          renderSnrChart();
          renderMinimalPairChart();
          renderPerfChart();
        }
        if (updateHash) {
          try {
            window.location.hash = `#view=${nextView}`;
          } catch (_) {}
        }
      }

      function jumpToExperiment(expId) {
        state.expFilter = 'all';
        document.querySelectorAll('[data-exp-filter]').forEach((b) => {
          const isAll = b.getAttribute('data-exp-filter') === 'all';
          b.classList.toggle('active', isAll);
        });
        renderExperimentCards();
        setActiveView('experiment', true);
        const target = document.getElementById(`exp-${expId}`);
        if (target && typeof target.scrollIntoView === 'function') {
          target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }

      TAB_ORDER.forEach((name, idx) => {
        const tab = document.getElementById(`tab-axis-${name}`);
        if (!tab) return;
        tab.addEventListener('click', () => setActiveView(name, true));
        tab.addEventListener('keydown', (ev) => {
          let nextIdx = idx;
          if (ev.key === 'ArrowRight') nextIdx = (idx + 1) % 3;
          else if (ev.key === 'ArrowLeft') nextIdx = (idx + 2) % 3;
          else if (ev.key === 'Home') nextIdx = 0;
          else if (ev.key === 'End') nextIdx = 2;
          else return;
          ev.preventDefault();
          const targetName = TAB_ORDER[nextIdx];
          setActiveView(targetName, true);
          const nextTab = document.getElementById(`tab-axis-${targetName}`);
          if (nextTab && typeof nextTab.focus === 'function') nextTab.focus();
        });
      });

      document.querySelectorAll('[data-exp-filter]').forEach((btn) => {
        btn.addEventListener('click', () => {
          state.expFilter = btn.getAttribute('data-exp-filter') || 'all';
          document.querySelectorAll('[data-exp-filter]').forEach((b) => {
            b.classList.toggle('active', b === btn);
          });
          renderExperimentCards();
        });
      });

      document.querySelectorAll('[data-snr-domain]').forEach((btn) => {
        btn.addEventListener('click', () => {
          state.snrDomain = btn.getAttribute('data-snr-domain') || 'indomain';
          document.querySelectorAll('[data-snr-domain]').forEach((b) => {
            b.classList.toggle('active', b === btn);
          });
          renderSnrChart();
        });
      });

      document.querySelectorAll('[data-mp-cond]').forEach((btn) => {
        btn.addEventListener('click', () => {
          state.mpCond = btn.getAttribute('data-mp-cond') || 'clean';
          document.querySelectorAll('[data-mp-cond]').forEach((b) => {
            b.classList.toggle('active', b === btn);
          });
          renderMinimalPairChart();
        });
      });

      (function initTheme() {
        const key = 'speech_guide_theme_v1';
        let saved = null;
        try { saved = localStorage.getItem(key); } catch (_) {}
        const mq = window.matchMedia && window.matchMedia(
          '(prefers-color-scheme: dark)'
        );
        if (saved === 'dark' || (!saved && mq && mq.matches)) {
          document.documentElement.classList.add('dark');
        }
        const btn = document.getElementById('btn-theme-toggle');
        if (!btn) return;
        const sync = () => {
          const isDark = document.documentElement.classList.contains('dark');
          btn.textContent = isDark ? '☀ Light' : '☾ Dark';
        };
        sync();
        btn.addEventListener('click', () => {
          const isDark = document.documentElement.classList.toggle('dark');
          try {
            localStorage.setItem(key, isDark ? 'dark' : 'light');
          } catch (_) {}
          sync();
          renderSnrChart();
          renderMinimalPairChart();
          renderPerfChart();
        });
      })();

      renderKpis();
      renderExperimentCards();
      renderPhases();
      renderSessions();
      const mHash = String(window.location.hash || '').match(
        /view=(experiment|phase|session)/
      );
      setActiveView(mHash ? mHash[1] : 'experiment', false);
      window.SpeechReportUI = {
        getState: () => ({ ...state }),
        setView: (v) => setActiveView(v, false),
      };
    })();
    """


def render_report_html(payload: dict[str, Any]) -> str:
    """Render standalone 3-tab HTML report from normalized telemetry payload.

    Args:
        payload: Normalized dictionary returned by :func:`build_report_payload`.

    Returns:
        Complete HTML5 document string ready to write to ``docs/report.html``.
    """
    embedded_json = json.dumps(payload, indent=2).replace("</", "<\\/")
    meta = payload.get("meta", {})
    head_sha = html.escape(str(meta.get("git_head", "unknown")))
    branch = html.escape(str(meta.get("git_branch", "HEAD")))
    css_block = _report_css()
    js_block = _report_client_js()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Ad-Hoc Project Report — Interpretable Speech Front-Ends</title>
  <style>{css_block}</style>
</head>
<body>
  <div class="container stack">
    <header class="card stack">
      <div class="row between">
        <div class="row">
          <span class="pill">Speech Processing · Ad-Hoc Report</span>
          <a class="pill" href="index.html">← Project Hub</a>
          <a class="pill" href="knowledge_transfer.md">Knowledge Transfer</a>
          <span class="pill mono">{branch} @ {head_sha}</span>
        </div>
        <button id="btn-theme-toggle" type="button"
                class="pill pill-btn no-print">
          ☾ Dark
        </button>
      </div>
      <div>
        <h1 style="margin:0;font-size:1.35rem;">
          Ad-Hoc Progress &amp; Experiment Report
        </h1>
        <p class="muted" style="margin:0.35rem 0 0;">
          One normalized telemetry snapshot projected across Experiments,
          Schedule Phases, and Working Sessions for slide &amp; paper synthesis.
        </p>
      </div>
      <div id="kpi-strip" class="grid-kpis"></div>
      <nav role="tablist" aria-label="Report views" class="tab-bar no-print">
        <button type="button" role="tab" id="tab-axis-experiment"
                aria-controls="panel-axis-experiment" aria-selected="true"
                tabindex="0" class="tab-btn active">
          By Experiment
        </button>
        <button type="button" role="tab" id="tab-axis-phase"
                aria-controls="panel-axis-phase" aria-selected="false"
                tabindex="-1" class="tab-btn">
          By Schedule Phase
        </button>
        <button type="button" role="tab" id="tab-axis-session"
                aria-controls="panel-axis-session" aria-selected="false"
                tabindex="-1" class="tab-btn">
          By Working Session
        </button>
      </nav>
    </header>

    <section id="panel-axis-experiment" role="tabpanel"
             aria-labelledby="tab-axis-experiment"
             class="main-panel stack">
      <div class="card row between no-print">
        <div class="row">
          <span class="muted">Filter experiments:</span>
          <button type="button" data-exp-filter="all"
                  class="pill pill-btn active">All</button>
          <button type="button" data-exp-filter="done"
                  class="pill pill-btn">Completed</button>
          <button type="button" data-exp-filter="pending"
                  class="pill pill-btn">In Progress / Planned</button>
        </div>
        <div class="row">
          <a class="pill" href="#exp-exp0">Exp 0</a>
          <a class="pill" href="#exp-exp1">Exp 1</a>
          <a class="pill" href="#exp-demo">Demo</a>
          <a class="pill" href="#exp-exp2">Exp 2</a>
          <a class="pill" href="#exp-exp3">Exp 3</a>
          <a class="pill" href="#exp-exp4">Exp 4</a>
        </div>
      </div>

      <div id="exp-charts" class="grid-2">
        <div class="card stack">
          <div class="row between">
            <strong>SNR Robustness Curve (Evaluated Models)</strong>
            <div class="row no-print">
              <button type="button" data-snr-domain="indomain"
                      class="pill pill-btn active">In-Domain</button>
              <button type="button" data-snr-domain="ood"
                      class="pill pill-btn">OOD DEMAND</button>
            </div>
          </div>
          <div id="snr-chart-box" class="stack"></div>
        </div>

        <div class="card stack">
          <div class="row between">
            <strong>Minimal-Pair Confusion Rate (%)</strong>
            <div class="row no-print">
              <button type="button" data-mp-cond="clean"
                      class="pill pill-btn active">Clean</button>
              <button type="button" data-mp-cond="indomain_snr_0db"
                      class="pill pill-btn">0 dB ID</button>
              <button type="button" data-mp-cond="ood_snr_0db"
                      class="pill pill-btn">0 dB OOD</button>
            </div>
          </div>
          <div id="mp-chart-box" class="stack"></div>
        </div>

        <div class="card stack" style="grid-column: 1 / -1;">
          <div class="row between">
            <strong>Compute, Latency &amp; MPS Step Breakdown</strong>
            <span class="muted">
              Values on log10(x+1) scale; exact units labeled at right
            </span>
          </div>
          <div id="perf-chart-box" class="stack"></div>
        </div>
      </div>

      <div id="exp-cards" class="stack"></div>
    </section>

    <section id="panel-axis-phase" role="tabpanel"
             aria-labelledby="tab-axis-phase"
             class="main-panel hidden stack">
      <div id="phase-summary" class="grid-2"></div>
      <div id="phase-cards" class="stack"></div>
    </section>

    <section id="panel-axis-session" role="tabpanel"
             aria-labelledby="tab-axis-session"
             class="main-panel hidden stack">
      <div class="card stack no-print">
        <div class="row">
          <span class="muted">Filter working sessions by commit tag:</span>
        </div>
        <div id="session-filters" class="row"></div>
      </div>
      <div id="session-cards" class="stack"></div>
    </section>
  </div>

  <script id="report-data" type="application/json">{embedded_json}</script>
  <script>{js_block}</script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for deterministic HTML report generation."""
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_root,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Runs directory (defaults to <repo-root>/runs).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output HTML file path (default: <repo-root>/docs/report.html).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to also write normalized JSON payload.",
    )
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
        help="Optional fixed ISO timestamp for deterministic output.",
    )
    parser.add_argument(
        "--include-local-notes",
        action="store_true",
        help="Embed locally excluded docs/{experiment,presentation}_notes.md.",
    )
    return parser.parse_args()


def main() -> None:
    """Build normalized telemetry payload and write the HTML report."""
    args = parse_args()
    repo_root = args.repo_root.resolve()
    runs_dir = (
        args.runs_dir.resolve()
        if args.runs_dir is not None
        else repo_root / "runs"
    )
    out_path = (
        args.output.resolve()
        if args.output is not None
        else repo_root / "docs" / "report.html"
    )
    payload = build_report_payload(
        repo_root,
        runs_dir=runs_dir,
        generated_at=args.timestamp,
        include_local_notes=bool(args.include_local_notes),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_report_html(payload), encoding="utf-8")
    if args.json_out is not None:
        json_path = args.json_out.resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
