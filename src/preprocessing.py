import pandas as pd
from typing import Tuple

STRUCTURED_FEATURE_COLUMNS = [
    "Billed Amount",
    "Procedure Code",
    "Diagnosis Code",
    "Insurance Type",
    "Follow-up Required",
    "service_month",
    "service_dayofweek",
]


def load_claims(data_path: str) -> pd.DataFrame:
    """Load the claim dataset from CSV."""
    df = pd.read_csv(data_path)
    return df


def build_target(df: pd.DataFrame, target_column: str = "Outcome") -> pd.Series:
    """Create a binary denial target from the labeled outcome."""
    target = (
        df[target_column]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("denied")
        .astype(int)
    )
    return target


def clean_claims(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize structured inputs and derive simple temporal features."""
    df = df.copy()
    df["Date of Service"] = pd.to_datetime(df["Date of Service"], errors="coerce")
    df["service_month"] = df["Date of Service"].dt.month.fillna(0).astype(int)
    df["service_dayofweek"] = df["Date of Service"].dt.dayofweek.fillna(0).astype(int)

    df["Billed Amount"] = pd.to_numeric(df["Billed Amount"], errors="coerce").fillna(0)
    df["Procedure Code"] = df["Procedure Code"].astype(str).fillna("Missing")
    df["Diagnosis Code"] = df["Diagnosis Code"].astype(str).fillna("Missing")
    df["Insurance Type"] = df["Insurance Type"].astype(str).fillna("Missing")

    df["Follow-up Required"] = (
        df["Follow-up Required"]
        .fillna("Missing")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"yes": "Yes", "no": "No", "nan": "Missing"})
    )
    return df


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned feature matrix for Phase 1 structured modeling."""
    df = clean_claims(df)
    return df[STRUCTURED_FEATURE_COLUMNS].copy()
