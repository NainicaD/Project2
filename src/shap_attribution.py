import argparse
import logging
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
import shap

from extract_features import build_preprocessor
from preprocessing import build_feature_matrix, build_target, load_claims


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def build_and_train_model(X, y, model_name: str):
    """Train a single model on full data and return it."""
    preprocessor = build_preprocessor()
    X_processed = preprocessor.fit_transform(X)
    
    if model_name == "gradient_boosting":
        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
        )
    else:  # random_forest
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            random_state=42,
            n_jobs=-1,
        )
    
    model.fit(X_processed, y)
    return model, preprocessor, X_processed


def compute_claim_shap_values(model, X_processed: np.ndarray, model_name: str):
    """Compute SHAP values for each claim."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_processed)
    return shap_values, explainer


def generate_claim_attribution(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    output_dir: str,
    model_name: str,
) -> None:
    """Generate and save per-claim SHAP attribution."""
    logging.info("Training %s model on full dataset", model_name)
    model, preprocessor, X_processed = build_and_train_model(X, y, model_name)
    
    logging.info("Computing SHAP values for %d claims", len(X))
    shap_values, explainer = compute_claim_shap_values(model, X_processed, model_name)
    
    # Create attribution dataframe
    feature_names = preprocessor.get_feature_names_out()
    
    # SHAP values can be multidimensional for some models
    # For binary classification, extract the positive class (index 1 or last)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]  # Use positive class
    elif len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]  # Use positive class dimension
    
    shap_df = pd.DataFrame(shap_values, columns=feature_names)
    shap_df["claim_id"] = df["Claim ID"].values
    shap_df["actual_denial"] = y.values
    shap_df["predicted_prob"] = model.predict_proba(X_processed)[:, 1]
    
    output_path = os.path.join(output_dir, f"{model_name}_shap_attribution.csv")
    shap_df.to_csv(output_path, index=False)
    logging.info("SHAP attribution saved to %s", output_path)
    
    # Save explainer for future use
    explainer_path = os.path.join(output_dir, f"{model_name}_shap_explainer.pkl")
    with open(explainer_path, "wb") as f:
        pickle.dump(explainer, f)
    logging.info("SHAP explainer saved to %s", explainer_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate per-claim SHAP attribution for Phase 2 models."
    )
    parser.add_argument(
        "--data-path",
        default="data/claim_data.csv",
        help="Path to the input claim dataset CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Directory to write SHAP attribution files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    logging.info("Loading data from %s", args.data_path)
    df = load_claims(args.data_path)
    X = build_feature_matrix(df)
    y = build_target(df)

    for model_name in ["gradient_boosting", "random_forest"]:
        generate_claim_attribution(df, X, y, args.output_dir, model_name)

    logging.info("SHAP attribution generation complete.")


if __name__ == "__main__":
    main()
