"""
DenialGuard — full-project decision-support + results demo.

Tabs:
  1. Score a claim — pick or build a claim, get a denial-risk band, the top-k
     most similar historical claims, a plain-language rationale, and a suggested
     action. This is retrieval-augmented denial PREVENTION, not just scoring.
  2. Phase 1 / Phase 2 / Phase 3 / Phase 4 — each phase's own saved
     metrics.json (+ figures, where a phase produces one), read straight off
     disk exactly like `results_tab` always did for Phase 4 alone. A "Run
     phase now" button re-runs that phase's real script (subprocess, same
     interpreter running Streamlit) if you want fresh numbers instead of
     whatever's currently on disk.
  3. Unified ablation — the cross-phase ladder (structured / +text /
     +retrieval / +both / oracle), from scripts/run_all_phases.py.

Nothing here trains anything by default — same "demo layer over finished
results" design as before. The "Run now" buttons are the one addition that
actually executes code (each phase's own script, unchanged), and only when
you click them.

Run:  streamlit run mlops_platform/demo/app.py
"""
from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from phase4_rag_agentic.src.data_gen import ICD10, PROCEDURE_BY_CPT, row_to_claim
from phase4_rag_agentic.src.features import RetrievalFeaturizer
from phase4_rag_agentic.src.llm_demo import explain_claim
from phase4_rag_agentic.src.retriever import ClaimRetriever

ART = ROOT / "phase4_rag_agentic" / "artifacts"
FIG = ART / "figures"

PHASE1_ART = ROOT / "phase1_baseline" / "artifacts"
PHASE2_ART = ROOT / "phase2_gbm_shap" / "artifacts"
PHASE3_ART = ROOT / "phase3_clinicalbert" / "artifacts"
UNIFIED_ART = ROOT / "artifacts"  # scripts/run_all_phases.py writes here

BAND_COLOR = {"HIGH": "#d03b3b", "ELEVATED": "#fab219", "LOW": "#0ca30c"}

st.set_page_config(page_title="DenialGuard", page_icon="🛡️", layout="wide")


@st.cache_data(show_spinner=False)
def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    import json
    with open(path) as f:
        return json.load(f)


def _run_script(script_rel: str, key: str, timeout: int = 900) -> None:
    """Renders a 'Run now' button that shells out to a real phase script
    (same Python interpreter running this Streamlit app), shows its output,
    and refreshes the page with fresh artifacts on success."""
    if st.button(f"▶ Run `{script_rel}` now", key=key):
        with st.spinner(f"Running {script_rel} — this can take up to a minute…"):
            result = subprocess.run(
                [sys.executable, str(ROOT / script_rel)],
                cwd=ROOT, capture_output=True, text=True, timeout=timeout,
            )
        if result.returncode == 0:
            st.success("Done — artifacts refreshed below.")
            with st.expander("stdout"):
                st.code(result.stdout[-4000:] or "(no output)")
            _load_json.clear()
            st.rerun()
        else:
            st.error(f"Failed (exit code {result.returncode}).")
            with st.expander("stderr", expanded=True):
                st.code(result.stderr[-4000:] or "(no output)")


@st.cache_resource
def load_artifacts():
    with open(ART / "bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    retriever = ClaimRetriever.load(ART / "claims_index.faiss")
    art = SimpleNamespace(
        encoder=bundle["encoder"],
        model_augmented=bundle["model_augmented"],
        retriever=retriever,
        featurizer=RetrievalFeaturizer(retriever, k=bundle["k"]),
        cost_operating_point=bundle["cost_operating_point"],
    )
    test = pd.read_parquet(ART / "test_predictions.parquet")
    return art, test


def _icd_options():
    return [c for codes in ICD10.values() for c in codes]


def score_tab(art, test):
    st.subheader("Score a claim for denial risk")
    st.markdown(
        "**What this does:** checks one insurance claim and estimates the "
        "chance it gets denied, using past claims that looked similar.\n\n"
        "**How to try it:**\n"
        "1. On the left, leave **\"Pick a sample claim\"** selected and choose "
        "any claim from the dropdown (they're sorted highest-risk first).\n"
        "2. Click the **Assess denial risk** button.\n"
        "3. The result appears on the right: a risk %, a plain-language reason, "
        "a suggested action, and the past claims it was compared against.\n\n"
        "(Or switch to **\"Build a claim\"** to type in your own claim details "
        "instead of picking an existing one.)"
    )
    left, right = st.columns([1, 1.4])

    with left:
        mode = st.radio("Claim source", ["Pick a sample claim", "Build a claim"],
                        horizontal=True)
        if mode == "Pick a sample claim":
            sample = test.sort_values("prob_augmented", ascending=False).head(200)
            options = sample["claim_id"].tolist()
            cid = st.selectbox("Claim (sorted by model risk)", options)
            row = test[test["claim_id"] == cid].iloc[0]
            claim = row_to_claim(row)
        else:
            payer = st.selectbox("Insurance", art.encoder.payers)
            cpt = st.selectbox("CPT (procedure)",
                               [f"{c} — {PROCEDURE_BY_CPT[c].label}" for c in art.encoder.cpts])
            cpt = cpt.split(" — ")[0]
            icd = st.selectbox("ICD-10 (diagnosis)", _icd_options())
            provider = st.selectbox("Provider", art.encoder.providers)
            billed = st.number_input("Billed amount ($)", 20.0, 20000.0,
                                     float(PROCEDURE_BY_CPT[cpt].base_cost))
            svc = st.date_input("Service date", value=pd.Timestamp("2024-06-01"))
            days = st.slider("Days until submitted", 0, 400, 30)
            sub = pd.Timestamp(svc) + pd.Timedelta(days=days)
            claim = row_to_claim(pd.Series({
                "claim_id": "LIVE-0001", "provider_id": provider,
                "patient_id": None, "icd10_code": icd, "cpt_code": cpt,
                "insurance_type": payer, "billed_amount": billed,
                "service_date": pd.Timestamp(svc), "submission_date": sub,
                "reason_code": None, "denied": None}))
        go = st.button("Assess denial risk", type="primary")

    with right:
        if not go:
            st.info("Choose or build a claim, then **Assess denial risk**.")
            return
        ds = explain_claim(art, claim)
        color = BAND_COLOR[ds.risk_band]
        st.markdown(
            f"<div style='padding:16px;border-radius:10px;background:{color}22;"
            f"border:1px solid {color}'>"
            f"<span style='font-size:2.4rem;font-weight:700;color:{color}'>"
            f"{ds.denial_probability:.0%}</span> "
            f"<span style='font-size:1.1rem;color:{color};font-weight:600'>"
            f"denial risk · {ds.risk_band}</span></div>",
            unsafe_allow_html=True)
        st.markdown(f"**Suggested action:** {ds.suggested_action}")
        st.markdown(f"**Why:** {ds.rationale}")

        st.markdown("**Most similar past claims (retrieved evidence)**")
        ev = pd.DataFrame([{
            "claim_id": e.claim.claim_id, "similarity": round(e.similarity, 3),
            "provider": e.claim.provider_id, "payer": e.claim.insurance_type,
            "cpt": e.claim.cpt_code, "billed": e.claim.billed_amount,
            "outcome": "DENIED" if e.claim.denied else "paid",
            "reason": e.claim.reason_code or "",
        } for e in ds.evidence])
        st.dataframe(ev, use_container_width=True, hide_index=True)
        if ds.top_reasons:
            st.caption("Denial reasons in this neighbourhood: "
                       + " · ".join(f"{r} ({n})" for r, n in ds.top_reasons))


def results_tab(art):
    st.subheader("Phase 4 results")
    cop = art.cost_operating_point
    c1, c2, c3 = st.columns(3)
    c1.metric("Cost-optimal threshold", f"{cop['threshold']:.2f}")
    c2.metric("Cost per claim", f"${cop['cost_per_claim']:.2f}")
    c3.metric("Savings vs do-nothing", f"${cop['savings_vs_do_nothing']:,.0f}")

    figs = [("ablation_auroc.png", "Ablation: retrieval lift, ceiling, leakage trap"),
            ("shap_bar.png", "Feature importance (green = retrieval features)"),
            ("calibration.png", "Calibration"),
            ("cost_curve.png", "Cost-sensitive operating point"),
            ("noise_sweep.png", "Label-noise robustness"),
            ("harmonization_psi.png", "Population stability (train vs test)")]
    cols = st.columns(2)
    for i, (fname, caption) in enumerate(figs):
        p = FIG / fname
        if p.exists():
            cols[i % 2].image(str(p), caption=caption, use_column_width=True)


def phase1_tab():
    st.subheader("Phase 1 — structured baseline (logistic regression + decision tree)")
    st.caption("SMOTE + RFE + stratified 5-fold CV, reproducing Hiremath et al. "
               "on the unified generated dataset. `phase1_baseline/src/train.py`.")
    _run_script("phase1_baseline/src/train.py", key="run_phase1")
    m = _load_json(PHASE1_ART / "metrics.json")
    if m is None:
        st.info("No results yet — click **Run** above.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Train / test prevalence",
             f"{m['train_prevalence']:.3f} / {m['test_prevalence']:.3f}")
    c2.metric("LR 5-fold CV AUROC",
             f"{m['logreg_cv5_auroc_mean']:.4f} ± {m['logreg_cv5_auroc_std']:.4f}")
    cop = m.get("cost_operating_point")
    if cop:
        c3.metric("Logreg savings vs do-nothing", f"${cop['savings_vs_do_nothing']:,.0f}")

    brier = m.get("brier", {})
    rows = [
        {"model": "Logistic regression (SMOTE+RFE)", **m["logreg"],
         "brier": brier.get("logreg")},
        {"model": "Decision tree (SMOTE)", **m["decision_tree"],
         "brier": brier.get("decision_tree")},
    ]
    st.dataframe(pd.DataFrame(rows)[["model", "auroc", "f1", "precision", "recall", "brier"]],
                use_container_width=True, hide_index=True)
    if cop:
        st.caption(f"Logreg cost-optimal threshold t={cop['threshold']:.2f} — "
                   f"${cop['cost_per_claim']:.2f}/claim (the F1/P/R above are at a "
                   f"fixed 0.5 threshold, not this one).")

    _population_shift_warning(m.get("population_shift", []))
    with st.expander("Raw metrics.json"):
        st.json(m)


def phase2_tab():
    st.subheader("Phase 2 — gradient boosting + SHAP")
    st.caption("GradientBoosting + RandomForest on the same structured features "
               "as Phase 1, with SHAP attribution. `phase2_gbm_shap/src/train.py`.")
    _run_script("phase2_gbm_shap/src/train.py", key="run_phase2")
    m = _load_json(PHASE2_ART / "metrics.json")
    if m is None:
        st.info("No results yet — click **Run** above.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Train / test prevalence",
             f"{m['train_prevalence']:.3f} / {m['test_prevalence']:.3f}")
    cop = m.get("cost_operating_point")
    if cop:
        c2.metric("GBM cost-optimal savings", f"${cop['savings_vs_do_nothing']:,.0f}")
    ea = m.get("error_analysis_vs_phase1")
    if ea:
        c3.metric("Net claims fixed vs Phase 1", f"{ea['net_improvement']:+d}")

    brier = m.get("brier", {})
    rows = [
        {"model": "Gradient boosting", **m["gradient_boosting"],
         "brier": brier.get("gradient_boosting")},
        {"model": "Random forest", **m["random_forest"],
         "brier": brier.get("random_forest")},
    ]
    st.dataframe(pd.DataFrame(rows)[["model", "auroc", "f1", "precision", "recall", "brier"]],
                use_container_width=True, hide_index=True)
    st.caption("F1/P/R above are at a fixed 0.5 threshold on unrebalanced models — "
              "understates recall regardless of AUROC; see the cost-optimal "
              "threshold below.")
    if cop:
        st.caption(f"GBM cost-optimal threshold t={cop['threshold']:.2f} — "
                   f"${cop['cost_per_claim']:.2f}/claim.")

    shap_fig = PHASE2_ART / "figures" / "shap_summary.png"
    if shap_fig.exists():
        st.image(str(shap_fig), caption="SHAP feature attribution (GBM)")

    if ea:
        st.markdown(f"**Error analysis vs Phase 1's logreg** (each model at its "
                   f"own cost-optimal threshold: baseline t={ea['baseline_threshold']:.2f}, "
                   f"GBM t={ea['new_threshold']:.2f}) — fixed **{ea['n_fixed']}**, "
                   f"broken **{ea['n_broken']}**, net **{ea['net_improvement']:+d}**. "
                   f"Different thresholds trade off cheap-FP vs. expensive-FN "
                   f"differently, so this raw claim count is noisier than the "
                   f"dollar-savings comparison above — read both together.")
        if ea["fixed_by_reason"]:
            st.caption("Top reasons among fixed claims: " +
                      ", ".join(f"{r} ({c})" for r, c in ea["fixed_by_reason"]))

    _population_shift_warning(m.get("population_shift", []))
    with st.expander("Raw metrics.json"):
        st.json(m)


def phase3_tab():
    st.subheader("Phase 3 — does the clinical note add signal?")
    st.caption("Structured-only / text-only / fused XGBoost + an empty-note "
              "leakage guardrail. `phase3_clinicalbert/src/pipeline.py` "
              "(TF-IDF encoder — the Claude zero-shot baseline in "
              "`llm_baseline.py` is never run from this app).")
    _run_script("phase3_clinicalbert/src/pipeline.py", key="run_phase3")
    m = _load_json(PHASE3_ART / "metrics.json")
    if m is None:
        st.info("No results yet — click **Run** above.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Text lift (fused − structured) AUROC", f"{m['text_lift_auroc']:+.4f}")
    c2.metric("Empty-note lift (guardrail, ~0 = clean)", f"{m['empty_note_lift_auroc']:+.4f}")
    cop = m.get("cost_operating_point")
    if cop:
        c3.metric("Fused-model savings vs do-nothing", f"${cop['savings_vs_do_nothing']:,.0f}")

    order = ["structured_only", "text_only", "structured_plus_text",
             "structured_plus_blank_note"]
    labels = {"structured_only": "Structured only", "text_only": "Text only",
             "structured_plus_text": "Structured + text",
             "structured_plus_blank_note": "Structured + BLANK note (guardrail)"}
    chart_df = pd.DataFrame({"model": [labels[k] for k in order],
                             "AUROC": [m[k]["auroc"] for k in order]}).set_index("model")
    st.bar_chart(chart_df)
    st.caption(f"Oracle ceiling AUROC: {m['oracle_ceiling_auroc']:.4f} "
              f"(max recoverable given the injected label rule)")

    rows = [{"model": labels[k], **m[k]} for k in order]
    st.dataframe(pd.DataFrame(rows)[["model", "auroc", "f1", "precision", "recall"]],
                use_container_width=True, hide_index=True)

    boot = m.get("text_lift_bootstrap", {})
    if boot:
        ci = boot["lift_ci"]
        p = boot["p_value_one_sided"]
        pstr = "<0.0005" if p == 0 else f"{p:.4f}"
        st.caption(f"Text lift 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}], p(1-sided)={pstr} "
                  f"— {'statistically clear' if ci[0] > 0 else 'CI includes 0'}.")
    st.caption(f"Brier: structured={m.get('brier_structured', float('nan')):.4f}  "
              f"fused={m.get('brier_fused', float('nan')):.4f}")

    verdict = []
    if m["text_lift_auroc"] <= 0.005:
        verdict.append("SIREN: no text lift")
    if abs(m["empty_note_lift_auroc"]) > 0.01:
        verdict.append("SIREN: empty-note lift non-zero — signal leaking via structured cols")
    if boot and boot["lift_ci"][0] <= 0:
        verdict.append("WARN: lift 95% CI includes 0")
    if verdict:
        st.warning("Verdict: " + "  ".join(verdict))
    else:
        st.success("Verdict: healthy — text lift bounded, guardrail clean")

    with st.expander("Raw metrics.json"):
        st.json(m)


def unified_tab():
    st.subheader("Unified cross-phase ablation")
    st.caption("One dataset, one temporal split: structured (P1/P2) → +text (P3) "
              "→ +retrieval (P4) → +both, all through the same XGBoost config. "
              "`scripts/run_all_phases.py`.")
    _run_script("scripts/run_all_phases.py", key="run_unified")
    m = _load_json(UNIFIED_ART / "unified_ablation.json")
    if m is None:
        st.info("No results yet — click **Run** above.")
        return

    fig = UNIFIED_ART / "unified_ablation.png"
    if fig.exists():
        st.image(str(fig), use_column_width=True)

    ladder = ["structured", "structured+text", "structured+retrieval",
             "structured+text+retrieval"]
    rows = []
    for name in ladder:
        r = m["models"][name]
        lift = m["lifts"].get(name)
        rows.append({
            "model": name, "auroc": r["auroc"], "f1": r["f1"],
            "lift_vs_structured": lift["lift_point"] if lift else None,
            "lift_ci_low": lift["lift_ci"][0] if lift else None,
            "lift_ci_high": lift["lift_ci"][1] if lift else None,
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(f"Oracle ceiling AUROC: {m['oracle_ceiling_auroc']:.4f}")

    cop = m.get("cost_operating_point_full")
    if cop:
        c1, c2, c3 = st.columns(3)
        c1.metric("Full-model cost-optimal threshold", f"{cop['threshold']:.2f}")
        c2.metric("Cost per claim", f"${cop['cost_per_claim']:.2f}")
        c3.metric("Savings vs do-nothing", f"${cop['savings_vs_do_nothing']:,.0f}")

    with st.expander("Raw unified_ablation.json"):
        st.json(m)


def _population_shift_warning(shift_rows: list[dict]) -> None:
    flags = [r for r in shift_rows if r.get("drift") in ("moderate", "major")]
    if flags:
        st.warning(
            "Population shift, train vs test (why CV AUROC and held-out test "
            "AUROC needn't agree — the temporal split concentrates late-filed, "
            "near-automatically-denied claims into the test window): " +
            ", ".join(f"{r['feature']} (PSI={r['psi']:.3f}, {r['drift']})" for r in flags))


def main():
    st.title("🛡️ DenialGuard — claim denial prediction, all 4 phases")
    st.caption("CS6140 · retrieval-augmented denial prevention (Phase 4) plus "
              "every phase's own saved results. Nothing here calls an external "
              "API or trains anything unless you click a **Run now** button.")

    tabs = st.tabs(["Score a claim (Phase 4)", "Phase 1", "Phase 2", "Phase 3",
                   "Phase 4 results", "Unified ablation"])
    with tabs[0]:
        if not (ART / "bundle.pkl").exists():
            st.error("Phase 4 artifacts not found.")
            _run_script("scripts/run_phase4.py", key="run_phase4_score")
        else:
            art, test = load_artifacts()
            st.caption(f"Index backend: **{art.retriever.backend}** · "
                      f"{len(art.retriever):,} historical claims indexed")
            score_tab(art, test)
    with tabs[1]:
        phase1_tab()
    with tabs[2]:
        phase2_tab()
    with tabs[3]:
        phase3_tab()
    with tabs[4]:
        st.subheader("Phase 4 — retrieval-augmented denial prediction")
        st.caption("FAISS/numpy retrieval features + XGBoost, with a leaky-index "
                  "contrast and label-noise/harmonization audits. "
                  "`scripts/run_phase4.py`.")
        _run_script("scripts/run_phase4.py", key="run_phase4_results")
        if not (ART / "bundle.pkl").exists():
            st.info("No results yet — click **Run** above.")
        else:
            art, _ = load_artifacts()
            results_tab(art)
    with tabs[5]:
        unified_tab()


if __name__ == "__main__":
    main()
