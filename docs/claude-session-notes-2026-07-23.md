# Claude Code session notes — 2026-07-23

Standalone record of what was run, found, and decided in this session, kept
outside chat history so it survives independent of Claude Code's own session
persistence.

## What was run

Environment: new conda env `claim-denial` (Python 3.11, not the `base` env's
3.9.6, which doesn't satisfy `pyproject.toml`'s `>=3.10`). Installed via
`pip install -e .` plus each phase's `requirements.txt`. XGBoost failed to
import (`libomp.dylib` not found — no Homebrew on this machine); fixed with
`conda install -c conda-forge llvm-openmp` into the env only, no system-level
changes.

Followed Het's actual instructions in `docs/team-update-2026-07-23.md` (not
the older root `README.md`, which is stale relative to the unified-data
pivot) — `pip install -e .` then `python scripts/run_all_phases.py`.

Ran, in the `claim-denial` env:
- `python scripts/run_all_phases.py` — unified cross-phase ablation
- `python phase1_baseline/src/train.py`
- `python phase2_gbm_shap/src/train.py`
- `python phase3_clinicalbert/src/pipeline.py` (TF-IDF encoder; the
  ClinicalBERT option and `llm_baseline.py`'s Claude API call were both
  intentionally NOT run — no `ANTHROPIC_API_KEY` set anywhere)

All four ran clean, no errors. `make test` does NOT currently work — the
Makefile references `phase1_baseline/tests`, `phase2_gbm_shap/tests`, and
`phase3_clinicalbert/tests`, none of which exist yet (only
`phase4_rag_agentic/tests` does).

### Results (unified ablation, `scripts/run_all_phases.py`)

| Model | AUROC | F1 |
|---|---|---|
| structured | 0.7341 | 0.4015 |
| + text (Phase 3) | 0.7705 | 0.4117 |
| + retrieval (Phase 4) | 0.7531 | 0.4107 |
| + both | 0.7948 | 0.4732 |
| oracle ceiling | 0.8827 | — |

Cost-optimal operating point: threshold 0.07, $25.74/claim, saves $658,160 vs
do-nothing. Matches Het's team-update numbers closely (0.733 / 0.769 / 0.755
/ 0.795 / 0.883).

### Results (individual phase scripts)

- Phase 1: logreg AUROC 0.7164 (F1 0.4648), decision tree AUROC 0.6679 (F1
  0.4352), LR 5-fold CV AUROC 0.6559 ± 0.0073.
- Phase 2: gradient boosting AUROC 0.7343 (F1 0.3485), random forest AUROC
  0.7307 (F1 0.2424). Top SHAP features: filing_days, log_billed,
  amount_ratio, cpt=99214/99213, payer=medicaid.
- Phase 3: structured-only 0.7341, text-only 0.6719, structured+text 0.7705,
  structured+blank-note 0.7343 (empty-note guardrail: lift +0.0002, i.e.
  clean — the text lift is not leaking through structured columns). Text
  lift +0.0364, 95% CI [+0.0268, +0.0462], p<0.0005.

## Code review findings (Phases 1–3 + shared deps)

No train/test leakage found anywhere — encoders/resamplers are correctly
fit on train only in all three phases, and the temporal split is used
consistently.

1. **Cosmetic bug** — `shared/config/settings.py:33`, field `model_stage`
   collides with pydantic's reserved `model_` namespace, firing a
   `UserWarning` on every single script run (any script that imports
   `shared.utils.eval`, which imports `settings`). Fix: rename the field or
   set `protected_namespaces=()` in `SettingsConfigDict`
   ([settings.py:16](../shared/config/settings.py#L16)).

2. **Makefile is stale** — `Makefile:10`'s `test` target lists test dirs for
   phases 1–3 that don't exist yet. `make test` currently fails outright.
   Matches TRACKER.md's own note that per-phase tests are still pending.

3. **F1 not apples-to-apples across phases** — `shared/utils/eval.py`'s
   `evaluate()` always thresholds at a fixed 0.5. Phase 1 trains with SMOTE
   (shifts the effective decision boundary), Phase 2/3 don't, so a GBM with a
   *better* AUROC than logistic regression can show a *worse* F1 purely
   because 0.5 is a bad cutoff for its unresampled, imbalance-skewed
   probabilities. AUROC comparisons across phases remain valid
   (threshold-independent); F1 comparisons are currently confounded by each
   phase's own resampling choice. `cost_optimal_threshold()` in
   `phase4_rag_agentic/src/pipeline.py:172` already computes a real optimal
   threshold for the fused model — worth applying uniformly if F1 is meant
   to be a cross-phase comparison metric.

4. **`phase3_clinicalbert/src/llm_baseline.py` is untested** — by design
   (gated on a real `ANTHROPIC_API_KEY`, no-ops without one), but flagging
   explicitly: the batch-submit / poll / parse-JSON logic has never actually
   been exercised against the live API in this session. Worth a real
   smoke-test with a key before trusting its numbers, especially the
   `output_config`/`json_schema` structured-output request shape.

## Colab notebook — built and verified

`colab_pipeline.ipynb` (repo root) now exists, built exactly per the plan
below. Generated via a script (`build_notebook.py`, scratchpad-only, not
checked in) rather than hand-authored JSON, so all quoting/escaping is
correct.

**Verified, not just generated:** executed end-to-end via
`jupyter nbconvert --to notebook --execute` in the `claim-denial` conda env
(after `pip install jupyter nbconvert ipykernel` into it). Zero error
outputs across all 47 cells. Every phase's numbers matched this session's
earlier direct-package runs exactly (Phase 1 logreg AUROC 0.7164, Phase 2 GBM
AUROC 0.7343, Phase 3 fused AUROC 0.7705, unified ablation ladder
0.7341/0.7705/0.7531/0.7948, oracle 0.8827) — confirms the flattening didn't
change behavior. Phase 4 standalone (not run earlier in this session) came
out at structured 0.7341 / augmented 0.7531 / leaky 0.9690 / oracle 0.8827,
consistent with the unified ablation's structured/retrieval numbers.

Adaptations made for the Colab context (noted in the notebook's own markdown
cells too):
- All `phase4_rag_agentic.src.*` / `shared.*` local-package imports and
  `sys.path.insert(...)` hacks removed — everything lives in one flat
  notebook namespace, executed top to bottom.
- `Path(__file__).resolve().parents[...]`-based artifact paths (each phase
  originally wrote to its own package-relative `artifacts/`) replaced with
  one `artifacts/{phase1,phase2,phase3,phase4}/` tree relative to the
  notebook's cwd.
- `plots.py`'s `_save()` helper gained a `plt.show()` call before
  `plt.close(fig)` so figures render inline in the notebook (the original
  ran headless via `matplotlib.use("Agg")` and only saved to disk).
- `shared/config/settings.py`'s `Settings`/MLflow plumbing dropped entirely
  — unused by any of the three run scripts, only ever an opt-in.
- `llm_baseline.py` excluded, as instructed — no Anthropic API call anywhere
  in the notebook.

Original plan (kept below for reference):

User wants a single `.ipynb` file that can be uploaded directly to Colab,
containing all the project code "line by line" (i.e. flattened out of the
package structure, since Colab won't have `phase4_rag_agentic.src.*` /
`shared.*` installed as a package).

Decided scope, via AskUserQuestion:
- **Scope: All 4 phases + the unified ablation** (`scripts/run_all_phases.py`),
  i.e. the full project minus the Phase 3 Claude API call
  (`llm_baseline.py` stays excluded).
- **Format: a real `.ipynb`** (not a flat `.py` with `# %%` markers).

Files that need to be inlined, in dependency order, with all
`phase4_rag_agentic.src.*` / `shared.*` relative imports stripped (Colab has
no local package, everything lands in one flat notebook namespace):

1. `shared/schemas/claim.py` — `ClaimRecord`, `InsuranceType`
2. `shared/config/settings.py` — `Settings` (optional in a Colab context;
   only `eval.py`'s unused `log_to_mlflow` path needs it)
3. `shared/utils/eval.py` — `evaluate`, `bootstrap_auroc_lift`, `EvalResult`
4. `phase4_rag_agentic/src/data_gen.py` — `ICD10`, `PROCEDURES`,
   `generate_claims`, `generate_dataset`, `row_to_claim`
5. `phase4_rag_agentic/src/labeling.py` — `label_claims`
6. `phase4_rag_agentic/src/features.py` — `StructuredEncoder`,
   `RetrievalFeaturizer`, `RETRIEVAL_FEATURE_NAMES`
7. `phase4_rag_agentic/src/retriever.py` — `ClaimRetriever`, numpy/faiss
   backend
8. `phase4_rag_agentic/src/pipeline.py` — `_temporal_split`, `_xgb`,
   `cost_optimal_threshold`, `build_and_train`, `save_artifacts` (adapt
   `ARTIFACT_DIR`, which is `__file__`-relative, to a plain `./artifacts`
   path for Colab)
9. `phase4_rag_agentic/src/plots.py`, `label_audit.py`, `harmonization.py` —
   Phase 4's figures/audits (used by `scripts/run_phase4.py`)
10. `phase3_clinicalbert/src/text_encoder.py` — `TfidfTextEncoder` (+
    optional `ClinicalBertEncoder`)
11. `phase3_clinicalbert/src/pipeline.py` — `run_phase3` (excludes
    `llm_baseline.py` deliberately)
12. `phase1_baseline/src/train.py` — `run_phase1`
13. `phase2_gbm_shap/src/train.py` — `run_phase2`
14. `scripts/run_phase4.py` — one-shot Phase 4 runner logic
15. `scripts/run_all_phases.py` — unified ablation table + ladder chart

All of these have already been read in full this session. Next step is to
assemble them into one `.ipynb`, in that order, as markdown-headed sections
per phase, with a first cell doing `!pip install` for the core stack
(numpy, pandas, scikit-learn, xgboost, shap, imbalanced-learn, matplotlib,
pyarrow, scipy, pydantic, pydantic-settings) and no `faiss`/`anthropic`
install (both optional, numpy/mock fallbacks used instead, matching how this
session ran it).
