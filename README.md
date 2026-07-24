# From Codes to Context: Claim Denial Prediction

CS6140 · Khoury College · Northeastern University · Summer 2026

Nainica Dasari · Het Suryakant Prajapati · Sruthilaya Umasankari Soma Shanmuga Sundaram

## Problem

Medical claim denials cost U.S. hospitals ~$19.7B/year. Existing automated
denial prediction relies only on structured billing fields (ICD-10, CPT,
insurance type, submission intervals) and ignores clinical narrative in
physician notes. This project asks whether unstructured clinical text and
historical denial patterns improve denial prediction over structured-only
baselines.

## Scope

The full plan is four progressive phases (below), each independently
evaluable, each producing AUROC/F1 comparable across phases in a final
ablation study. **All four phases are in scope for the course deliverable** —
there is no reduced "core" set, as promised in the proposal.

What's simplified is *when infra gets built*, not the modeling scope:
- No Docker/Terraform/CI/MLflow up front — that was solving a problem we
  don't have yet.
- The one platform piece that stays in scope is a **presentation/demo site**
  (owned by Sruthilaya): a Streamlit app covering every phase's saved
  results (metrics, SHAP, calibration, the unified ablation) plus a
  retrieval-augmented claim scorer, so the same app carries the final
  presentation. See [Quickstart](#quickstart) to run it, and
  [TRACKER.md](TRACKER.md) for status.

## Phases

**Data note (2026-07-23 pivot):** all four phases now run on one unified,
controlled synthetic generator (`phase4_rag_agentic/src/data_gen.py` +
`labeling.py`) instead of three unrelated datasets (Kaggle claims, MIMIC-IV,
Synthea) — MIMIC-IV-Note access never landed, and the old Kaggle-only data
had no learnable signal at all (every model sat at chance). One population,
one temporal split, a synthetic clinical note per claim, and a documented,
auto-calibrated fault-injection labeling rule (~19% prevalence, CMS ACA
2024) make the cross-phase ablation valid and the label risk auditable
instead of assumed. Full rationale: [docs/unified_data_architecture.md](docs/unified_data_architecture.md).

Each phase owner is responsible for their model **and** the evaluation rigor
below (cost-sensitive metrics, calibration, error analysis) — see
[Evaluation & rigor](#evaluation--rigor).

| Phase | Data | Method | Owner |
|---|---|---|---|
| 1 — Structured baseline | Unified generator, structured fields only | Reproduce Hiremath et al.: logistic regression + decision tree, SMOTE, backward elimination, stratified k-fold CV | Het |
| 2 — Gradient boosting + SHAP | Same as Phase 1 | GradientBoosting + RandomForest (sklearn), SHAP attribution per claim | Nainica |
| 3 — Clinical text | Unified generator + synthetic `clinical_note` per claim | TF-IDF (default) or Bio_ClinicalBERT (optional) note encoder fused with structured features; empty-note ablation as a leakage guardrail; optional Claude zero-shot baseline for comparison (gated on an API key, never required) | Het |
| 4 — Retrieval-augmented | Same unified generator, embeddings include a provider block | FAISS/numpy index over historical claims; retrieval features (neighbour denial rate, similarity-weighted score, ...) added to the classifier; a deliberately leaky variant reported alongside as a cautionary contrast | Sruthilaya |

Ownership is split so each person owns one "classical" and one "advanced"
piece where possible, and so no one person is stuck doing only baseline
work or only novel work — Phase 3 depends on Phase 2's classifier, so Het
(Phase 3) and Nainica (Phase 2) coordinate at that handoff. Sruthilaya's
Phase 4 plus the demo site is the platform-facing track, sized to match a
single phase plus a scoped-down (not full MLOps) presentation layer.

Current result (unified ablation, `python scripts/run_all_phases.py`,
temporal held-out test): structured 0.734 AUROC → **+text (Phase 3) 0.771**
→ +retrieval (Phase 4) 0.753 → **+both 0.795**, oracle ceiling 0.883. Text
and retrieval recover *different* latent signals and stack — structured-only
features are insufficient on their own, and each later phase adds real,
statistically-clear lift (paired bootstrap CI, not just a point estimate).
This replaces the old prototype's Kaggle-only sanity check, which plateaued
at chance (~0.5 AUROC) and motivated the pivot above.

## Evaluation & rigor

AUROC/F1 alone reads as a class exercise. To show industrial thinking
without building infra we don't need yet, every phase reports:

- **Cost-sensitive metrics** — a false negative (missed denial, no appeal
  filed) and a false positive (wasted appeal effort) aren't symmetric costs.
  Each phase reports a precision/recall operating point chosen against an
  assumed $-per-claim cost, not just AUROC.
- **Calibration** — a calibration curve (or Brier score) alongside
  discrimination metrics, since a threshold-based appeal workflow needs
  trustworthy probabilities, not just correct ranking.
- **Error analysis** — for phases 2–4, a short writeup of *which* claims
  the new phase fixes that the previous phase missed. This is the actual
  payoff of the progressive design and feeds the final ablation study.
- **Label risk, stated explicitly** — every phase's `denied` label comes
  from the same injected, log-additive fault-injection rule
  (`phase4_rag_agentic/src/labeling.py`), not a real payer's adjudication —
  auto-calibrated to ~19% prevalence (CMS ACA 2024), auditable (label-noise
  sweep, prevalence-calibration check, "recover the rule" test), and flagged
  as synthetic in every phase's report rather than presented as ground truth.

## Repo layout

```
.
├── phase1_baseline/       # Het — LR + DT, SMOTE, stratified k-fold
├── phase2_gbm_shap/       # Nainica — GradientBoosting/RandomForest + SHAP
├── phase3_clinicalbert/   # Het — TF-IDF/ClinicalBERT text fusion + empty-note guardrail
├── phase4_rag_agentic/    # Sruthilaya — unified data generator, FAISS retrieval, LLM-assisted inference
├── shared/                # Everyone — claim schema, eval harness (AUROC/F1, cost-sensitive metrics, calibration)
├── mlops_platform/demo/   # Sruthilaya — Streamlit app over every phase's results (`make demo`)
├── scripts/               # run_phase4.py, run_all_phases.py (unified cross-phase ablation)
├── colab_pipeline.ipynb   # all 4 phases + the ablation flattened into one Colab-runnable notebook
├── data/                  # raw/ processed/ external — gitignored
└── docs/adr/              # architecture decisions, kept with their reasoning
```

Every phase reads from `shared/schemas` and writes metrics through
`shared/utils/eval.py` so results stay comparable across phases.

## Quickstart

```bash
pip install -e .                       # deps are declared per phase, too
python scripts/run_all_phases.py       # unified cross-phase ablation (the headline table above)
```

Individual phases: `python phase1_baseline/src/train.py`,
`phase2_gbm_shap/src/train.py`, `phase3_clinicalbert/src/pipeline.py`
(add `--encoder clinicalbert` for the optional BERT path), and
`python scripts/run_phase4.py` (`--fast` to skip the label-noise sweep).

Demo site: `streamlit run mlops_platform/demo/app.py` — six tabs (one per
phase plus the unified ablation, plus a retrieval-augmented claim scorer),
each reading that phase's saved `metrics.json`/figures with a **Run now**
button to regenerate them live. No API key or external service required
anywhere; Phase 3's optional Claude zero-shot baseline
(`phase3_clinicalbert/src/llm_baseline.py`) is the one piece never wired
into any of the above — it only runs if invoked directly with
`ANTHROPIC_API_KEY` set.

No local Python set up? `colab_pipeline.ipynb` runs the same four phases +
ablation standalone on a stock Google Colab CPU runtime.

## Tracking

Deliverables, owners, and status live in [TRACKER.md](TRACKER.md), not here —
keep this README as the stable project description and let the tracker
change week to week.
