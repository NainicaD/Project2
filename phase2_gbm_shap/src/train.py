"""
Phase 2 — gradient boosting + SHAP, on the unified dataset. Replaces Phase 1's
LR/DT with GradientBoosting + RandomForest and adds per-feature SHAP attribution,
so we can say WHICH structured signals drive denial before the later phases add
text (Phase 3) and retrieval (Phase 4). Same StructuredEncoder + temporal split
as every phase, so the AUROC is comparable and the SHAP ranking is over the same
feature space. Notably, SHAP here can only attribute to observable billing
fields — it structurally cannot see the note-only necessity signal, which is
exactly the gap Phase 3 fills.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.ensemble import (GradientBoostingClassifier,  # noqa: E402
                              RandomForestClassifier)
from sklearn.metrics import brier_score_loss  # noqa: E402

from phase1_baseline.src.train import _lr_pipeline  # noqa: E402
from phase4_rag_agentic.src.data_gen import generate_dataset  # noqa: E402
from phase4_rag_agentic.src.features import StructuredEncoder  # noqa: E402
from phase4_rag_agentic.src.harmonization import population_shift_report  # noqa: E402
from phase4_rag_agentic.src.pipeline import (_temporal_split,  # noqa: E402
                                             cost_optimal_threshold)
from shared.utils.eval import evaluate  # noqa: E402

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
FIG_DIR = ARTIFACT_DIR / "figures"
PHASE = "phase2"


def _mean_abs_shap(explainer, X: np.ndarray) -> np.ndarray:
    """Reduce SHAP output to mean|SHAP| per feature, robust to the several shapes
    shap returns across versions (list per class / 3-D stack / 2-D)."""
    sv = explainer.shap_values(X)
    sv = np.asarray(sv)
    if sv.ndim == 3:  # (n, feat, class) or (class, n, feat)
        sv = sv[:, :, 1] if sv.shape[-1] == 2 else sv[1]
    return np.abs(sv).mean(axis=0)


def _error_analysis(y_true: np.ndarray, p_baseline: np.ndarray, p_new: np.ndarray,
                    reason_code: np.ndarray, n_top: int = 5) -> dict:
    """Which claims does the NEW model (Phase 2) get right that the BASELINE
    (Phase 1's logreg) gets wrong, and vice versa? Each model judged at its own
    cost-optimal threshold (the operating point a real team would actually run
    at), not a shared 0.5. README asks for this "what does the new phase fix"
    writeup for phases 2-4; this is Phase 2's."""
    t_base = cost_optimal_threshold(y_true, p_baseline)["threshold"]
    t_new = cost_optimal_threshold(y_true, p_new)["threshold"]
    pred_base = (p_baseline >= t_base).astype(int)
    pred_new = (p_new >= t_new).astype(int)

    fixed = (pred_base != y_true) & (pred_new == y_true)
    broken = (pred_base == y_true) & (pred_new != y_true)

    def _top_reasons(mask: np.ndarray) -> list[tuple[str, int]]:
        codes = reason_code[mask]
        codes = codes[~pd.isna(codes)]
        if len(codes) == 0:
            return []
        vals, counts = np.unique(codes, return_counts=True)
        order = np.argsort(-counts)
        return [(str(vals[i]), int(counts[i])) for i in order[:n_top]]

    return {
        "baseline_threshold": float(t_base),
        "new_threshold": float(t_new),
        "n_fixed": int(fixed.sum()),
        "n_broken": int(broken.sum()),
        "net_improvement": int(fixed.sum() - broken.sum()),
        "fixed_by_reason": _top_reasons(fixed),
        "broken_by_reason": _top_reasons(broken),
    }


def run_phase2(n: int = 40_000, seed: int = 42, shap_sample: int = 2000) -> dict:
    df = generate_dataset(n=n, seed=seed)
    train, test = _temporal_split(df)
    enc = StructuredEncoder().fit(train)
    Xtr, Xte = enc.transform(train), enc.transform(test)
    ytr, yte = train["denied"].to_numpy(), test["denied"].to_numpy()
    names = enc.feature_names

    # Deliberately NOT rebalanced (no SMOTE, no class_weight/sample_weight) —
    # keeps AUROC identical to the original model. That means F1/P/R below at
    # the fixed 0.5 threshold understate recall on this ~78%-majority-class
    # problem regardless of AUROC; the cost-optimal threshold further down is
    # the fairer operating point to read, not the 0.5 row.
    gbm = GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                     learning_rate=0.1, random_state=42).fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, n_jobs=-1,
                                random_state=42).fit(Xtr, ytr)
    p_gbm = gbm.predict_proba(Xte)[:, 1]
    p_rf = rf.predict_proba(Xte)[:, 1]
    r_gbm = evaluate(yte, p_gbm, PHASE, "gradient-boosting").as_dict()
    r_rf = evaluate(yte, p_rf, PHASE, "random-forest").as_dict()

    # Cost-sensitive operating point for the better-by-AUROC model (GBM), same
    # accounting as Phases 3/4 (COST_FN=$400, COST_FP=$40) — not just F1@0.5.
    cost_operating_point = cost_optimal_threshold(yte, p_gbm)

    # Calibration: are the predicted probabilities trustworthy, not just
    # correctly ranked?
    brier = {
        "gradient_boosting": float(brier_score_loss(yte, p_gbm)),
        "random_forest": float(brier_score_loss(yte, p_rf)),
    }

    # Error analysis (README: "for phases 2-4, which claims does the new phase
    # fix that the previous phase missed"). Retrains Phase 1's own logreg
    # pipeline on this run's identical Xtr/ytr split so the comparison is
    # apples-to-apples, not a re-derivation of Phase 1's baseline.
    p_lr = _lr_pipeline().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    error_analysis = _error_analysis(yte, p_lr, p_gbm, test["reason_code"].to_numpy())

    # Population-shift check: same temporal-split caveat as Phase 1 — the test
    # window is enriched in late-filed (near-automatically denied) claims, so
    # absolute AUROC here isn't a stationary-population estimate.
    shift_report = population_shift_report(train, test)

    # ---- SHAP attribution on the GBM ----
    import shap
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Xte), size=min(shap_sample, len(Xte)), replace=False)
    explainer = shap.TreeExplainer(gbm)
    mean_abs = _mean_abs_shap(explainer, Xte[idx])
    order = np.argsort(mean_abs)[::-1]
    top = [(names[i], float(mean_abs[i])) for i in order[:12]]

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    labels = [t[0] for t in top][::-1]
    vals = [t[1] for t in top][::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(labels, vals, color="#4C78A8")
    plt.xlabel("mean |SHAP|  (impact on denial log-odds)")
    plt.title("Phase 2 — structured feature attribution (GBM)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=150)
    plt.close()

    return {
        "phase": PHASE,
        "n_train": int(len(train)), "n_test": int(len(test)),
        "train_prevalence": float(ytr.mean()),
        "test_prevalence": float(yte.mean()),
        "gradient_boosting": r_gbm,
        "random_forest": r_rf,
        "shap_top_features": top,
        "cost_operating_point": cost_operating_point,
        "brier": brier,
        "error_analysis_vs_phase1": error_analysis,
        "population_shift": shift_report.to_dict(orient="records"),
    }


def main(n: int = 40_000, seed: int = 42, save: bool = True) -> dict:
    m = run_phase2(n=n, seed=seed)
    print("\n================ PHASE 2 SUMMARY ================")
    print(f"n_train={m['n_train']} n_test={m['n_test']}  "
          f"train prevalence={m['train_prevalence']:.3f}  test prevalence={m['test_prevalence']:.3f}")
    print(f"{'model':22s} {'AUROC':>7s} {'F1':>7s} {'P':>7s} {'R':>7s} {'Brier':>7s}")
    for key, brier_key in [("gradient_boosting", "gradient_boosting"),
                           ("random_forest", "random_forest")]:
        r = m[key]
        print(f"{key:22s} {r['auroc']:7.4f} {r['f1']:7.4f} {r['precision']:7.4f} "
              f"{r['recall']:7.4f} {m['brier'][brier_key]:7.4f}")
    print("(F1/P/R above are at a fixed 0.5 threshold on unrebalanced models — "
          "understates recall on this imbalanced problem regardless of AUROC; "
          "see the cost-optimal threshold below for the operating point a real "
          "team would actually use.)")
    print("top SHAP features (structured):")
    for name, val in m["shap_top_features"][:6]:
        print(f"  {name:28s} {val:.4f}")

    cop = m["cost_operating_point"]
    print(f"\nGBM cost-optimal: t={cop['threshold']:.2f}  ${cop['cost_per_claim']:.2f}/claim  "
          f"saves ${cop['savings_vs_do_nothing']:,.0f} vs do-nothing")

    ea = m["error_analysis_vs_phase1"]
    print(f"\nerror analysis vs Phase 1 logreg (each model at its own cost-optimal "
          f"threshold: baseline t={ea['baseline_threshold']:.2f}, GBM t={ea['new_threshold']:.2f}):")
    print(f"  fixed (Phase 1 wrong, Phase 2 right):  {ea['n_fixed']}")
    print(f"  broken (Phase 1 right, Phase 2 wrong):  {ea['n_broken']}")
    print(f"  net improvement: {ea['net_improvement']:+d} claims")
    if ea["fixed_by_reason"]:
        print("  top reasons among fixed claims:")
        for reason, count in ea["fixed_by_reason"]:
            print(f"    {count:5d}  {reason}")

    shift_flags = [r for r in m["population_shift"] if r.get("drift") in ("moderate", "major")]
    if shift_flags:
        print("\npopulation-shift flags (train vs test, same caveat as Phase 1):")
        for r in shift_flags:
            print(f"  {r['feature']:20s} psi={r['psi']:.3f}  ({r['drift']})")

    if save:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        with open(ARTIFACT_DIR / "metrics.json", "w") as f:
            json.dump(m, f, indent=2)
        print(f"metrics -> {ARTIFACT_DIR / 'metrics.json'}  (shap_summary.png in figures/)")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    main(n=args.n, seed=args.seed, save=not args.no_save)
