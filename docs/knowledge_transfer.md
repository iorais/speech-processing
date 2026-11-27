# Knowledge Transfer & Anti-Offloading Playbook

> **Goal:** Let autonomous AI agents eliminate repetitive engineering grunt work (**extraneous load**) without depriving *you* of the productive struggle (**germane load**) needed to explain every equation, experimental control, bug fix, and anomaly cold in your Dec 3 presentation, live demo Q&A, and Dec 10 final report.

Enforced automatically via [AGENTS.md](../AGENTS.md) (§ 2 & § 7) and operationalized on demand through [the `knowledge-transfer` workspace skill](../.agents/skills/knowledge-transfer/SKILL.md).

---

## 1. Why This Playbook Exists: The AI Performance–Learning Paradox

Default AI workflows create a dangerous split between **short-term output quality** and **long-term human understanding**:

- **Harmful Cognitive Offloading vs. Healthy Tool Use (Risko & Gilbert, 2016):** Offloading low-level mechanics (boilerplate tests, linter formatting, worktree orchestration) frees working memory. Offloading higher-order sensemaking—causal interpretation, error diagnosis, and trade-off reasoning—leaves your own mental model unbuilt.
- **Metacognitive Laziness & Cognitive Surrender (Fan et al., 2025; Gerlich, 2025):** Polished, authoritative AI summaries trigger an **illusion of competence** (inflated Judgments of Learning). Because fluent prose reads effortlessly, learners skip monitoring whether they could actually reconstruct the logic under Q&A pressure.
- **The Performance Paradox (Bjork & Bjork):** AI maximizes frictionless immediate fluency (*performance*), which often *reduces* durable retention and transfer (*learning*) unless **desirable difficulties** are deliberately re-introduced.

The fix is **structured sequencing**: agents run faster and cleaner on execution, while guardrails force *human-first cognition* on scientific claims, core DSP/ML mechanics, and retrieval checks.

---

## 2. Cognitive Science × AI Collaboration Matrix

| Learning-Science Principle | Default AI Trap | Project Guardrail & AI Countermeasure |
| :--- | :--- | :--- |
| **Cognitive Load Theory** *(Sweller)* | Offloading *everything* removes germane schema-building alongside extraneous clutter. | **Strict split:** Agents own boilerplate/tests/runs (**extraneous**); you own math traces, causal claims, and slide narrative (**germane**). |
| **Desirable Difficulties** *(Bjork & Bjork)* | Frictionless "one-click" summaries make hard ideas feel deceptively easy. | **Controlled friction:** Every Chat Review Brief withholds retrieval answers by default and surfaces non-obvious anomalies to diagnose yourself. |
| **ICAP Framework** *(Chi & Wylie, 2014)* | Reading Chat Review Briefs traps you in **Passive** or shallow **Active** ("LGTM") tiers. | Force **Constructive** (writing hypotheses & interpretations in `docs/experiment_notes.md`) and **Interactive** (Feynman teach-back & Socratic debate) modes. |
| **Retrieval Practice & Pretesting** *(Roediger & Karpicke, 2006; Slamecka & Graf, 1978)* | Never recalling without notes masks blind spots until live Q&A. | **Mode A Prediction Gate** before peeking at `eval_summary.json` + **2–3 closed-book prompts** in every branch review. |
| **Metacognitive Calibration** *(Koriat; Fan et al., 2025)* | Fluent LLM prose inflates confidence beyond true recall. | Always attach a **1–5 confidence score** before revealing an answer to catch **overconfident misses** early. |
| **Self-Explanation & Elaborative Interrogation** *(Chi et al., 1994)* | Memorizing *what* happened ("93.48% vs. 82.52%") without *why* fails follow-up probes. | **Mode C Feynman Coach:** Explain mechanisms in plain English; agent critiques only hidden causal gaps instead of rewriting for you. |
| **Spacing, Interleaving & Dual Coding** *(Cepeda et al., 2006; Rohrer & Taylor, 2007; Paivio, 1986)* | Blocked cramming right before Dec 3 collapses cross-experiment contrasts; pure text lacks signal intuition. | **Interleaved Mastery Log** below mixing Exp 0–4 + paired hands-on exploration in [snake_app.py](../apps/snake_app.py), [eda_app.py](../apps/eda_app.py), and [index.html](index.html). |

---

## 3. Division of Cognitive Labor

| Extraneous Load *(Agent-Owned)* | Germane Load *(Human-Owned — Protected by `AGENTS.md` § 7)* |
| :--- | :--- |
| Dataset downloads, manifest scripts, RAM cache packing, worktree orchestration | Pre-experiment predictions (*expected winners, bottleneck, failure mode*) |
| Model training CLI plumbing, telemetry logging, Ruff formatting, unit & E2E suites | Tracing **one `(1, 16000)` clip** through shapes, dtypes, sample rates, and equations |
| Extracting raw metrics, PNG/SVG plots, and building `docs/report.html` tables | Authoring the causal takeaways in `docs/experiment_notes.md` & `docs/presentation_notes.md` |
| Finding mechanical edge bugs (short clips, NaNs, UI races) in isolated tests | Explaining *why* empirical anomalies happen and defending architectural trade-offs |

> **Hard Rule:** Agents never overwrite your scientific interpretations in [experiment_notes.md](experiment_notes.md) or [presentation_notes.md](presentation_notes.md) unless you write a draft first and explicitly request critique or editing.

---

## 4. The 20-Minute Post-Milestone Absorption Routine

Run this lightweight routine right before saying *"LGTM, merge"* on any milestone branch:

1. **Predict Before You Peek *(2 min)*** — Before inspecting `eval_summary.json` (or using **Mode A**), jot 3 numbers/failure modes you expect and why. Circle whichever actual result surprises you most.
2. **Read the Spine & Trace One Tensor *(8 min)*** — Skip test suites and Streamlit/CSS glue. Open only the **2–4 Spine Hotspots** listed in the brief and hand-trace one `(1, 16000)` `16 kHz` `float32` waveform end-to-end (frames, feature dims, normalization, logits, output gate).
3. **Write the Scientific Claim Yourself *(4 min)*** — Draft 3–5 sentences in [experiment_notes.md](experiment_notes.md) or [presentation_notes.md](presentation_notes.md) explaining *what happened and why* without copying agent prose.
4. **Interleaved 3-Question Retrieval Check *(4 min)*** — Answer the brief's **Knowledge Transfer Block** prompts cold (plus a `1–5` confidence rating) *before* checking the code, mixing in one older milestone question.
5. **Tactile "Break & Play" Sanity Check *(2 min)*** — Launch [snake_app.py](../apps/snake_app.py) or [index.html](index.html), feed `"tree"` vs. `"three"`, sweep SNR down to `0 dB` and `−5 dB`, and watch where predictions flip.

---

## 5. Quick Prompts to Activate the Skill

When you want an interactive coaching session instead of an execution run, use prompts like:

- **Mode A (Pre-Result Gate):** `"Use knowledge-transfer Mode A on the finished run — don't show the numbers yet, ask for my predictions first."`
- **Mode B (Spine Trace):** `"Walk me through the top 3 spine hotspots on this branch using knowledge-transfer Mode B so I can trace one (1, 16000) clip."`
- **Mode C (Feynman Check):** `"Use knowledge-transfer Mode C — let me explain why [X] happened, then critique my causal chain without rewriting it."`
- **Mode D (Q&A Defense Drill):** `"Run knowledge-transfer Mode D: ask me 4 interleaved professor-style questions one at a time, ask my 1–5 confidence, and grade calibration."`
- **Mode E (Spaced Review):** `"Run knowledge-transfer Mode E against the Mastery Log in docs/knowledge_transfer.md and quiz 3 due items."`
- *You can also pair this with `/grill-me` when resolving new experimental design decisions.*

---

## 6. Concept & Anomaly Mastery Log (Spaced Retrieval Tracker)

**Instructions:** Try explaining each prompt **cold** before opening the linked Spine Reference. Update `Last Tested`, `Confidence (1–5)`, `Calibration` (*Calibrated hit*, *Overconfident miss*, *Underconfident hit*), and `Next Review` after running **Mode D** or **Mode E**.

| ID | Scope | Prompt / Concept to Explain Cold *(Answers Intentionally Withheld)* | Spine Reference | Last Tested | Conf (1–5) | Calibration | Next Review |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `KT-01` | Exp 0 | Why does GSC v2 require `16 kHz` (`8 kHz` Nyquist) specifically for `"tree"` vs. `"three"`, and how do speaker hashes prevent leakage across splits? | [presentation_notes.md](presentation_notes.md), [constants.py](../src/speech_kws/data/constants.py) | `—` | `—` | `Pending` | `2026-11-27` |
| `KT-02` | Exp 0/2 | Why must `SincNetFrontend` bandpass cutoffs `(f1, f2)` stay in `float32` (`autocast` disabled) under FP16 MPS, and why does `LogMelFrontend` match `101` frames? | [frontends.py](../src/speech_kws/models/frontends.py), [mps_benchmark.json](../runs/mps_benchmark.json) | `—` | `—` | `Pending` | `2026-11-27` |
| `KT-03` | Exp 1 | Why does a **left-to-right Bakis topology** fit spoken words better than an ergodic HMM, and why does `GMMHMMCWS` subtract row-wise max before saving `float16` logits? | [gmm_hmm.py](../src/speech_kws/models/gmm_hmm.py) | `—` | `—` | `Pending` | `2026-11-27` |
| `KT-04` | Exp 1 | Why does `SpecAugment2D` mask `torchaudio`'s `(B, D, T)` view cleanly via `transpose(1, 2)` and pass `iid_masks=True` on Metal MPS? | [spec_augment.py](../src/speech_kws/models/spec_augment.py) | `—` | `—` | `Pending` | `2026-11-28` |
| `KT-05` | Exp 1 *(Anomaly)* | Why did **Mel-Conformer** score higher at **20 dB in-domain noise (`94.91%`) than on Clean (`93.48%`)**, and **GMM-HMM** higher at **20 dB OOD DEMAND (`85.75%`) than on Clean (`82.52%`)**? | [mel_conformer eval](../runs/mel_conformer_s42_20261124_003027/eval/eval_summary.json), [gmm_hmm eval](../runs/gmm_hmm_s42_20261124_001553/eval/eval_summary.json) | `—` | `—` | `Pending` | `2026-11-27` |
| `KT-06` | Exp 1 *(Error)* | Why did `"tree" -> "three"` confusion reach **63.21%** on GMM-HMM at 0 dB in-domain vs. **15.03%** on Mel-Conformer (`23.83%` vs. `10.36%` Clean)? | [mfcc.py](../src/speech_kws/features/mfcc.py), [eval_summary.json](../runs/gmm_hmm_s42_20261124_001553/eval/eval_summary.json) | `—` | `—` | `Pending` | `2026-11-28` |
| `KT-07` | Exp 1 *(Eval Math)* | Why is McNemar's test exact binomial when `n_disc < 25` and Edwards continuity-corrected $\chi^2$ above, and what bug occurred on exact ties (`15 vs. 15`) without `max(0.0, ...)`? | [metrics.py](../src/speech_kws/eval/metrics.py) | `—` | `—` | `Pending` | `2026-11-28` |
| `KT-08` | Exp 1 *(DSP Fix)* | Why did `extract_mfcc_39` crash on ultra-short clips (`L <= 160` samples, `< 3` frames) before Tier-5 hardening, while normal `16000`-sample outputs remain bit-identical? | [mfcc.py](../src/speech_kws/features/mfcc.py) | `—` | `—` | `Pending` | `2026-11-29` |
| `KT-09` | Snake DI | Trace how `(1, N)` non-`16 kHz` audio flows cleanly through `AcousticFrontend`, `FeatureClassifier`, `CommandPredictor`, and `CommandGate` (VAD, confidence `NaN` guard, cooldown, 180° guard). | [interfaces.py](../src/speech_kws/demo/interfaces.py), [snake.py](../src/speech_kws/demo/snake.py) | `—` | `—` | `Pending` | `2026-11-28` |
| `KT-10` | Web JS | What caused the initial Web JS `createLogMelFrontEnd()` correlation mismatch against Python `extract_log_mel` (`winPadLeft = 56` centering inside `nFFT = 512`), and why must keyboard controls bypass `model.predict`? | [index.html](index.html) | `—` | `—` | `Pending` | `2026-11-29` |
