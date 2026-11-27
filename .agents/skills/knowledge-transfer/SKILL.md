---
name: knowledge-transfer
description: >-
  Guides evidence-based human knowledge absorption when collaborating with AI
  agents on experiments, codebases, and presentations. Use when reviewing a
  milestone or Chat Review Brief, inspecting new experiment results, tracing core
  DSP/ML code paths, preparing for Q&A defense drills, self-explaining
  anomalies, or updating the mastery log in docs/knowledge_transfer.md.
---

# Knowledge Transfer & Anti-Offloading Skill

Helps the human convert agent-built code and experiment outputs into durable,
recallable mastery for technical reviews, live demos, and presentation Q&A.
Full cognitive-science foundations and the **Concept & Anomaly Mastery Log**
live in `docs/knowledge_transfer.md`.

## Core Guardrails (Always Active)

1. **Human-First Sequencing (No Spoilers):** Never reveal explanations,
   solutions, or numerical takeaways before the human submits their prediction,
   trace, or explanation during Modes A–E.
2. **Protect Germane Load:** Do not write or overwrite the human's scientific
   claims in `docs/experiment_notes.md` or `docs/presentation_notes.md`. Offer
   raw tables, anomalies, and targeted critiques only after reading a draft.
3. **Spine Over Glue:** Direct attention to 2–4 math/DSP/architecture spine
   files first; summarize UI plumbing and test scaffolding as secondary context.

---

## Mode A — Pre-Result Prediction Gate

*When:* New training or evaluation artifacts exist (e.g., `train_summary.json`,
`eval/eval_summary.json`), before sharing numbers.

1. Announce only which experiment finished and which conditions were run.
2. Ask the human for **2–3 short predictions** (accuracy range, worst
   noise/minimal-pair failure mode, or hardware bottleneck) plus a **1–5
   confidence rating** on each.
3. Wait for their reply.
4. Reveal the actual metrics side-by-side against their predictions, explicitly
   highlighting the largest discrepancy ("prediction error" signals what to
   investigate next) and asking the human to hypothesize *why* it differed.

## Mode B — 15-Minute Spine Walkthrough & Tensor Trace

*When:* Reviewing a landed branch or onboarding onto an agent-written module.

1. Read the branch diff (`git diff --stat main..HEAD`) and select strictly **2–4
   Spine Hotspots** (core DSP, model math, eval statistics, or DI contracts).
2. Summarize glue/test files in one line each so the reviewer skips boilerplate.
3. Prompt the human to trace **one concrete input** (e.g., `(1, 16000)` float32
   audio at `16 kHz`) across shape, dtype, sample rate, units, and output
   semantics through those spine files.
4. Wait for their trace; point out only dropped invariants (e.g., `float32` vs.
   `float16`, centering offset, sample rate mismatch) with file/line pointers.

## Mode C — Feynman / Self-Explanation Coach

*When:* The human wants to verify they truly understand an equation, bug fix,
or empirical surprise.

1. Ask the human to explain the target mechanism or anomaly in plain language
   ("as if to a classmate before looking at the code").
2. Wait for their explanation.
3. Identify:
   - What is causally accurate.
   - At most **1–2 hidden assumptions or missing causal links**.
   - **One probing follow-up question** ("What happens if X changes?").
4. Wait for the revised explanation before offering concise slide phrasing.

## Mode D — Interleaved Socratic Defense Drill

*When:* Preparing for Dec 3 Q&A or testing cross-experiment synthesis.

1. Select **3–5 questions** mixing at least **two milestones** (interleaving,
   e.g., Exp 0 splits/Nyquist + Exp 1 GMM-HMM/Conformer/McNemar + Snake DI).
2. Ask **one question at a time** and ask for both the answer and a **1–5
   confidence score**.
3. Wait after every question. Grade both **correctness** and **calibration**:
   - *Calibrated hit* (high conf, right)
   - *Overconfident miss* (high conf, wrong — highest priority to revisit)
   - *Underconfident hit* (low conf, right)
4. Keep track of misses to add to `docs/knowledge_transfer.md`.

## Mode E — Spaced Review & Mastery Check-In

*When:* Starting or wrapping up a working session.

1. Read the **Concept & Anomaly Mastery Log** in `docs/knowledge_transfer.md`.
2. Pick **2–3 items** due for review or flagged as *Overconfident miss*.
3. Quiz them in shuffled order (one at a time, no hints unless requested).
4. Summarize score and calibration, and propose updated `Last Tested`,
   `Confidence`, `Calibration`, and `Next Review` rows for user approval before
   updating `docs/knowledge_transfer.md`.

---

## Verification Checklist Before Closing Any Mode

- [ ] No answers or explanations leaked prior to a human attempt.
- [ ] `docs/experiment_notes.md` and `docs/presentation_notes.md` narrative
      prose left human-authored.
- [ ] All cited file paths, symbols, and numbers verified directly in workspace
      files or outputs.
