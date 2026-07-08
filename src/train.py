import argparse
import logging
import os
from typing import Dict

import mlflow
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from extract_features import build_preprocessor
from preprocessing import build_feature_matrix, build_target, load_claims


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def build_pipeline(model_name: str, preprocessor, n_selected_features: int = 20):
    if model_name == "logistic":
        selector = RFE(
            estimator=LogisticRegression(
                solver="liblinear", max_iter=1000, random_state=42
            ),
            n_features_to_select=n_selected_features,
            step=1,
        )
        return ImbPipeline(
            [
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42)),
                ("feature_selector", selector),
                (
                    "classifier",
                    LogisticRegression(
                        solver="liblinear", max_iter=1000, random_state=42
                    ),
                ),
            ]
        )

    if model_name == "decision_tree":
        return ImbPipeline(
            [
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42)),
                (
                    "classifier",
                    DecisionTreeClassifier(max_depth=6, random_state=42),
                ),
            ]
        )

    raise ValueError(f"Unknown model name: {model_name}")


def evaluate_model(
    pipeline,
    X,
    y,
    n_splits: int = 5,
) -> Dict[str, float]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    roc_aucs = []
    f1_scores = []

    for fold, (train_index, test_index) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        roc_aucs.append(roc_auc_score(y_test, y_proba))
        f1_scores.append(f1_score(y_test, y_pred, average="binary"))

        logging.info(
            "Fold %d: AUROC=%.4f, F1=%.4f",
            fold,
            roc_aucs[-1],
            f1_scores[-1],
        )

    return {
        "mean_auroc": float(np.mean(roc_aucs)),
        "std_auroc": float(np.std(roc_aucs)),
        "mean_f1": float(np.mean(f1_scores)),
        "std_f1": float(np.std(f1_scores)),
    }


def log_experiment(name: str, metrics: Dict[str, float]) -> None:
    mlflow.set_experiment("claim_denial_phase1")
    with mlflow.start_run(run_name=name):
        for metric_name, value in metrics.items():
            mlflow.log_metric(metric_name, value)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the Phase 1 structured claim denial baseline."
    )
    parser.add_argument(
        "--data-path",
        default="data/claim_data.csv",
        help="Path to the input claim dataset CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Directory to write trained models and artifacts.",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=5,
        help="Number of stratified cross-validation folds.",
    )
    parser.add_argument(
        "--n-features",
        type=int,
        default=20,
        help="Number of features to keep during backward elimination for logistic regression.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    logging.info("Loading data from %s", args.data_path)
    df = load_claims(args.data_path)
    X = build_feature_matrix(df)
    y = build_target(df)

    preprocessor = build_preprocessor()

    models = {
        "logistic_rfe": build_pipeline(
            "logistic", preprocessor, n_selected_features=args.n_features
        ),
        "decision_tree": build_pipeline("decision_tree", preprocessor),
    }

    for model_name, pipeline in models.items():
        logging.info("Evaluating %s baseline", model_name)
        metrics = evaluate_model(pipeline, X, y, n_splits=args.cv_splits)
        logging.info(
            "%s results: AUROC=%.4f +/- %.4f, F1=%.4f +/- %.4f",
            model_name,
            metrics["mean_auroc"],
            metrics["std_auroc"],
            metrics["mean_f1"],
            metrics["std_f1"],
        )
        log_experiment(model_name, metrics)

    logging.info("Phase 1 baseline training complete.")


if __name__ == "__main__":
    main()
