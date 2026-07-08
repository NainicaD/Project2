# claim-denial-prediction

A machine learning project for predicting claim denials using synthetic healthcare data.

## Dataset

The project uses the **Synthetic Healthcare Claims Dataset** from Kaggle.

### Option 1: Use the Dataset Already in the Repository (Recommended for Easy Setup)

The dataset is included in the `/data` folder. Simply clone the repository and start using:

```bash
git clone <repository-url>
cd claim-denial-prediction
```

The `claim_data.csv` file is ready to use in `data/` directory.

### Option 2: Download Directly from Kaggle

If you prefer to download the latest version from Kaggle or contribute to the project:

1. **Install Kaggle CLI:**
   ```bash
   pip install kaggle
   ```

2. **Set up Kaggle API credentials:**
   - Go to https://www.kaggle.com/settings/account
   - Click "Create New API Token"
   - Move the downloaded `kaggle.json` to `~/.kaggle/kaggle.json`:
     ```bash
     mkdir -p ~/.kaggle
     mv ~/Downloads/kaggle.json ~/.kaggle/
     chmod 600 ~/.kaggle/kaggle.json
     ```

3. **Download the dataset:**
   ```bash
   kaggle datasets download -d abuthahir1998/synthetic-healthcare-claims-dataset -p data/
   unzip data/synthetic-healthcare-claims-dataset.zip -d data/
   ```

**Dataset Source:** [Synthetic Healthcare Claims Dataset](https://www.kaggle.com/datasets/abuthahir1998/synthetic-healthcare-claims-dataset)

## Phase 1: Structured Baseline

Phase 1 trains logistic regression and decision tree baselines on structured claim features.

### Run Phase 1 training

```bash
python src/train.py --data-path data/claim_data.csv --output-dir models --cv-splits 5 --n-features 20
```

### What this script does

- loads the claim data from `data/claim_data.csv`
- builds a cleaned structured feature matrix from claim fields
- applies SMOTE for class balancing
- runs stratified k-fold cross-validation
- evaluates logistic regression with backward elimination and a decision tree baseline
- logs metrics to MLflow for experiment tracking

## Notes

- The repository contains the dataset directly for easy sharing.
- Option 2 remains available for users who want to refresh data from Kaggle.

## Phase 2: Gradient Boosting and Random Forest with SHAP Attribution

Phase 2 replaces Phase 1 models with ensemble methods and adds SHAP explainability for per-claim interpretability.

### Run Phase 2 training

```bash
python src/phase2_train.py --data-path data/claim_data.csv --output-dir models --cv-splits 5
```

### Generate per-claim SHAP attribution

```bash
python src/shap_attribution.py --data-path data/claim_data.csv --output-dir models
```

### What this does

- Trains Gradient Boosting and Random Forest models on structured features with SMOTE balancing
- Evaluates both models using stratified k-fold cross-validation
- Generates SHAP (SHapley Additive exPlanations) values for each claim
- Creates CSV files with per-claim feature attribution showing which features influenced each prediction
- Saves SHAP explainers for future use and visualization

### Output

- `gradient_boosting_shap_attribution.csv` — Per-claim SHAP values with predictions
- `random_forest_shap_attribution.csv` — Per-claim SHAP values with predictions
- `gradient_boosting_shap_explainer.pkl` — Serialized SHAP explainer object
- `random_forest_shap_explainer.pkl` — Serialized SHAP explainer object

Each CSV contains:
- SHAP values for each preprocessed feature
- `claim_id` — Claim identifier
- `actual_denial` — Ground truth label (1=denied, 0=not denied)
- `predicted_prob` — Model's predicted probability of denial

