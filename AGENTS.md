# Workspace Engineering & Code Review Rules

## 1. Roles & Collaboration Model

- **Agent (Author + First-Pass Reviewer):** Writes modular, tested code, runs a
  mandatory pre-commit review, keeps commits small and tagged, and opens clear
  GitHub Pull Requests.
- **Human (Reviewer + High-Level Steerer):** Reviews Pull Requests for
  architecture, experimental design, and clarity, and steers direction via PR
  comments or chat.
- Communicate in simple, accurate language. Structure diffs and PR descriptions
  so the reviewer can focus on key design choices rather than boilerplate.

---

## 2. GitHub PR Workflow (Option A)

- **Never commit directly to `main`.** Always create a branch off an up-to-date
  `main` using `<tag>/<short-slug>` (for example: `infra/review-process`,
  `data/eda-tools`, `exp1/gmm-hmm`).
- Keep each PR small and focused. Break large tasks into smaller PRs or a short
  sequence of single-purpose commits.
- Open PRs with `gh pr create` following `.github/pull_request_template.md`.
  Include a **Guided Review Map** highlighting which files contain key design
  decisions versus tests or boilerplate, plus any trade-offs or open questions.
- **Addressing review feedback:** When asked to respond to PR comments, read
  all conversation and inline review threads via `gh`, address each comment in
  focused follow-up commit(s), re-run checks and agent review, push, and reply
  concisely to each thread.
- **Merge strategy:** Use **Rebase and merge** so every small tagged commit
  stays intact in linear history on `main`. Wait for the human to merge (or
  explicitly ask the agent to merge). On a solo GitHub repo, self-Approve and
  Request Changes are disabled by GitHub, so reviewer feedback arrives as
  `Comment` reviews.

---

## 3. Commit Discipline & Tagging

- Each commit must accomplish **one focused task**. Split larger work into
  multiple small commits.
- Prefix every commit subject with one or more uppercase tags (`[TAG]` or
  `[TAG1][TAG2]`):
  - `[DOC]` — Documentation, `README.md`, `docs/index.html`, notes
  - `[DATA]` — Datasets, downloads, manifests, split/leakage checks, noise
    mixing, augmentation, EDA, and data visualization
  - `[DSP]` — Signal processing and acoustic features (Log-Mel, MFCC, LPCC, PLP,
    framing/windowing)
  - `[MODEL]` — Architectures, front-ends (`LogMel`, `SincNet`),
    Conformer/HMM/Whisper wrappers, training loops
  - `[EVAL]` — Evaluation harness, metrics, SNR sweeps, statistical tests
    (McNemar), JSD, probing/CCA, result plots
  - `[EXP<num>]` — Experiment-specific configs, scripts, and runs (`[EXP0]`,
    `[EXP1]`, `[EXP2]`, `[EXP3]`, `[EXP4]`)
  - `[DEMO]` — Interactive Streamlit apps (`apps/eda_app.py`), live 4-model
    inference UI, Voice-Controlled Snake
  - `[TEST]` — Unit/integration tests, fixtures, hardware smoke tests
  - `[INFRA]` — Environment (`uv`, `pyproject.toml`, `uv.lock`, `Makefile`),
    Ruff/tooling, CI, GitHub templates, workspace rules (`AGENTS.md`)
  - `[FIX]` — Bug, numerical stability, or MPS fixes (typically paired, e.g.
    `[MODEL][FIX]`)
  - `[REFACTOR]` — Behavior-preserving cleanup or style alignment (typically
    paired, e.g. `[DSP][REFACTOR]`)

---

## 4. Commit Message Format

- **Line 1 (Subject):** `[TAG]... Imperative summary` — roughly 80 characters
  max (hard cap 80, aim for <= 72). Use simple, accurate language.
- **Line 2:** Blank line.
- **Body (wrap at ~80 chars):**
  - 1–3 concise bullets explaining *what* changed and *why*.
  - `Tests:` exact lint/test commands run and observed pass/skip/fail counts
    (or `N/A — docs/config only` when no code changed).
  - `Review:` 1-line summary of the pre-commit agent review and any catch fixed.

Example:

```text
[EXP1][MODEL] Add Mel-Conformer training script with cosine warmup

- Add deterministic training loop backed by the int16 RAM cache and YAML cfg.
- Save resolved config, metrics, and best validation checkpoint per run dir.
- Keep STFT in float32 and apply gradient clipping for stable MPS training.

Tests:
- uv run ruff check src scripts apps tests (0 errors)
- uv run pytest tests/test_models.py -v (4 passed)

Review: Passed agent review; fixed unseeded DataLoader worker shuffle.
```

---

## 5. Mandatory Agent Pre-Commit Review Gate

Before running `git commit`, inspect the full staged diff (`git diff --cached`)
and verify every check:

1. **Scope:** Strictly one focused task; no stray edits, debug prints, or
   unintended files.
2. **Repo hygiene:** No raw datasets, `.wav`/`.npy` files, checkpoints, `runs/`,
   or credentials staged.
3. **Correctness & edge cases:** Shapes, dtypes, and boundary cases (silent,
   short, or empty inputs) handled safely.
4. **Speech/ML invariants (when relevant):** Speaker-disjoint train/val/test
   splits preserved, train vs. test noise partitions separated, deterministic RNG
   seeds, float32 numerical safety (STFT, SincNet cutoffs, log), and Apple
   Silicon MPS compatibility.
5. **Style & linting:** Passes `uv run ruff format --check` and
   `uv run ruff check` against `ruff.toml`.
6. **Tests:** Relevant `pytest` tests added/updated and run after the final
   edit; exact observed results recorded in the commit message.

---

## 6. Coding Style (Google Style Guide) & Testing Standards

- **Python (Google Python Style Guide):**
  - Enforced via `ruff.toml`: 80-character line limit, sorted imports, Python
    3.12 idioms, and Google-style docstrings (`Summary.`, `Args:`, `Returns:`,
    `Raises:`) on public modules, classes, and functions.
  - Explicit type annotations on public signatures.
  - Clear names (`snake_case`, `CapWords`, `UPPER_CASE`); short single-letter
    math/audio names (`x`, `y`, `t`, `f1`, `f2`, `sr`) allowed only where
    standard and obvious.
  - Small, modular, reusable functions; avoid hidden mutable global state.
  - Comments explain *why* (especially DSP/ML math assumptions), not *what*.
- **HTML/CSS/JS (`docs/index.html`):** Follow Google HTML/CSS/JS Style Guide
  basics (2-space indent, `const`/`let`, semantic HTML).
- **Testing:** Add or update focused `pytest` unit tests whenever adding or
  modifying logic in `src/`, `scripts/`, or `eval/`. Never claim checks pass
  unless run after the last edit.
- **Local verification commands:**
  - `uv run ruff format --check src scripts apps tests`
  - `uv run ruff check src scripts apps tests`
  - `uv run pytest -v`
