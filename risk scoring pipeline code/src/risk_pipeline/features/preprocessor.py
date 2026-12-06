"""Scikit-learn ColumnTransformer builders for mixed tabular features."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    scaler_type: str = "standard",
) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer handling imputation, encoding, and scaling."""
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "robust":
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Expected 'standard' or 'robust'.")

    transformers = []
    if numeric_columns:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ]
        )
        transformers.append(("num", num_pipe, list(numeric_columns)))

    if categorical_columns:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, list(categorical_columns)))

    if not transformers:
        raise ValueError("At least one numeric or categorical column is required.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )
