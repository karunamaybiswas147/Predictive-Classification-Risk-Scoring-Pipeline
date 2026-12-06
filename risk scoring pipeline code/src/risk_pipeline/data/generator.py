"""Reproducible imbalanced tabular credit/fraud risk dataset generator."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def generate_imbalanced_risk_dataset(
    n_samples: int = 3000,
    minority_ratio: float = 0.08,
    anomaly_ratio: float = 0.04,
    missing_rate: float = 0.02,
    target_column: str = "is_high_risk",
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic imbalanced tabular dataset with structural anomalies and missingness."""
    if n_samples < 100:
        raise ValueError("n_samples must be >= 100")
    if not (0.01 <= minority_ratio <= 0.45):
        raise ValueError("minority_ratio must be in [0.01, 0.45]")
    if not (0.0 <= anomaly_ratio <= 0.25):
        raise ValueError("anomaly_ratio must be in [0.0, 0.25]")
    if not (0.0 <= missing_rate <= 0.25):
        raise ValueError("missing_rate must be in [0.0, 0.25]")

    rng = np.random.default_rng(random_state)

    n_anomalies = int(round(n_samples * anomaly_ratio))
    n_regular = n_samples - n_anomalies

    # Regular population clustered around realistic financial behaviors
    annual_income = rng.lognormal(mean=10.95, sigma=0.45, size=n_regular)
    debt_to_income = np.clip(rng.beta(a=2.3, b=5.5, size=n_regular), 0.01, 0.95)
    credit_utilization = np.clip(rng.beta(a=2.0, b=4.5, size=n_regular), 0.0, 1.0)
    account_age_months = np.clip(rng.gamma(shape=4.0, scale=14.0, size=n_regular), 1.0, 240.0)
    num_late_payments = rng.poisson(lam=0.35 + 1.8 * debt_to_income, size=n_regular)
    transaction_velocity_7d = rng.poisson(lam=4.5 + 3.0 * credit_utilization, size=n_regular)
    loan_amount = np.clip(
        annual_income * rng.uniform(0.08, 0.45, size=n_regular) + rng.normal(0.0, 1500.0, size=n_regular),
        500.0,
        150000.0,
    )
    savings_balance = np.clip(
        annual_income * rng.uniform(0.02, 0.35, size=n_regular) * (1.1 - 0.5 * debt_to_income),
        0.0,
        250000.0,
    )

    employment_choices = np.array(["full_time", "part_time", "self_employed", "unemployed"])
    employment_status = rng.choice(employment_choices, size=n_regular, p=[0.64, 0.14, 0.14, 0.08])
    home_choices = np.array(["mortgage", "rent", "own"])
    home_ownership = rng.choice(home_choices, size=n_regular, p=[0.44, 0.38, 0.18])

    # Latent linear + non-linear interaction risk signal for regular samples
    emp_risk = np.where(
        employment_status == "unemployed",
        1.4,
        np.where(employment_status == "part_time", 0.5, 0.0),
    )
    linear_score = (
        3.4 * (debt_to_income - 0.30)
        + 2.6 * (credit_utilization - 0.32)
        + 0.75 * num_late_payments
        + 0.14 * (transaction_velocity_7d - 5.5)
        - 0.018 * (account_age_months - 48.0)
        - 0.65 * np.log1p(annual_income / 50000.0)
        + 1.3 * (debt_to_income * credit_utilization)
        + emp_risk
        + rng.normal(0.0, 0.45, size=n_regular)
    )

    # Calibrate intercept so overall positive rate matches target minority_ratio
    expected_anomaly_pos = 0.75 * n_anomalies
    target_regular_pos = max(1.0, minority_ratio * n_samples - expected_anomaly_pos)
    target_regular_rate = np.clip(target_regular_pos / max(n_regular, 1), 0.005, 0.45)

    # Binary search intercept to match target_regular_rate closely
    low, high = -12.0, 12.0
    for _ in range(40):
        mid = 0.5 * (low + high)
        mean_p = float(np.mean(_sigmoid(linear_score + mid)))
        if mean_p < target_regular_rate:
            low = mid
        else:
            high = mid
    intercept = 0.5 * (low + high)
    probs_regular = _sigmoid(linear_score + intercept)
    y_regular = rng.binomial(n=1, p=probs_regular, size=n_regular)

    df_regular = pd.DataFrame(
        {
            "annual_income": np.round(annual_income, 2),
            "debt_to_income": np.round(debt_to_income, 4),
            "credit_utilization": np.round(credit_utilization, 4),
            "account_age_months": np.round(account_age_months, 1),
            "num_late_payments": num_late_payments.astype(float),
            "transaction_velocity_7d": transaction_velocity_7d.astype(float),
            "loan_amount": np.round(loan_amount, 2),
            "savings_balance": np.round(savings_balance, 2),
            "employment_status": employment_status,
            "home_ownership": home_ownership,
            target_column: y_regular.astype(int),
        }
    )

    if n_anomalies > 0:
        # Structural out-of-distribution anomalies isolated in scaled Euclidean space
        anom_income = rng.uniform(12000.0, 280000.0, size=n_anomalies)
        anom_dti = rng.uniform(0.72, 0.99, size=n_anomalies)
        anom_util = rng.uniform(0.85, 1.0, size=n_anomalies)
        anom_age = rng.uniform(1.0, 8.0, size=n_anomalies)
        anom_late = rng.integers(5, 14, size=n_anomalies).astype(float)
        anom_vel = rng.integers(24, 55, size=n_anomalies).astype(float)
        anom_loan = rng.uniform(95000.0, 195000.0, size=n_anomalies)
        anom_savings = rng.uniform(0.0, 800.0, size=n_anomalies)
        anom_emp = rng.choice(employment_choices, size=n_anomalies, p=[0.20, 0.20, 0.25, 0.35])
        anom_home = rng.choice(home_choices, size=n_anomalies, p=[0.20, 0.65, 0.15])
        y_anom = rng.binomial(n=1, p=0.78, size=n_anomalies)

        df_anom = pd.DataFrame(
            {
                "annual_income": np.round(anom_income, 2),
                "debt_to_income": np.round(anom_dti, 4),
                "credit_utilization": np.round(anom_util, 4),
                "account_age_months": np.round(anom_age, 1),
                "num_late_payments": anom_late,
                "transaction_velocity_7d": anom_vel,
                "loan_amount": np.round(anom_loan, 2),
                "savings_balance": np.round(anom_savings, 2),
                "employment_status": anom_emp,
                "home_ownership": anom_home,
                target_column: y_anom.astype(int),
            }
        )
        df = pd.concat([df_regular, df_anom], ignore_index=True)
    else:
        df = df_regular

    # Shuffle deterministically
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Inject realistic missing values in select feature columns (never target)
    if missing_rate > 0.0:
        cols_with_missing = [
            "annual_income",
            "credit_utilization",
            "savings_balance",
            "employment_status",
        ]
        for col in cols_with_missing:
            mask = rng.random(len(df)) < missing_rate
            df.loc[mask, col] = np.nan

    return df
