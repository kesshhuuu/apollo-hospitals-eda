import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------
# 1. Load Raw Relational Tables with Strict 'None' Preservation
# ---------------------------------------------------------
RAW_DIR = Path("apollo hospitals - Python Project")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

NA_TOKENS = ["", "NA", "N/A", "null", "NULL", "nan", "NaN"]

def load_and_join_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_fact = pd.read_csv(
        RAW_DIR / "apollo_appointments_fact.csv",
        keep_default_na=False,
        na_values=NA_TOKENS
    )
    df_dim = pd.read_csv(
        RAW_DIR / "apollo_doctors_dim.csv",
        keep_default_na=False,
        na_values=NA_TOKENS
    )

    # Prefix dimension columns (except join key doctor_id) to prevent _x/_y collisions
    dim_renamed = df_dim.rename(
        columns={col: f"doc_{col}" for col in df_dim.columns if col != "doctor_id"}
    )

    # Relational Star Join: Fact LEFT JOIN Dim on doctor_id
    df_master = df_fact.merge(dim_renamed, on="doctor_id", how="left", validate="many_to_one")

    # Parse date columns cleanly for time-series analysis
    df_master["appointment_date"] = pd.to_datetime(df_master["appointment_date"], format="%Y-%m-%d")
    df_master["booking_date"] = pd.to_datetime(df_master["booking_date"], format="%Y-%m-%d")
    df_master["appointment_year_month"] = df_master["appointment_date"].dt.to_period("M").astype(str)

    # ---------------------------------------------------------
    # 2. Mandatory Mathematical & Integrity Assertions
    # ---------------------------------------------------------
    assert len(df_master) == 75000, f"Row count mismatch post-join: {len(df_master)}"
    assert df_master["appointment_id"].is_unique, "Duplicate appointment_id detected!"
    assert df_master["doc_doctor_name"].isna().sum() == 0, "Unmatched doctor_id rows after LEFT JOIN!"

    # Verify categorical 'None' preservation (must not be converted to NaN)
    none_cols = [
        "patient_chronic_condition",
        "membership_type",
        "insurance_provider",
        "cancellation_reason",
    ]
    for col in none_cols:
        assert df_master[col].isna().sum() == 0, f"True nulls found in {col}; 'None' string was corrupted!"
        assert (df_master[col] == "None").sum() > 0, f"Expected literal 'None' categories missing in {col}!"

    # Verify Completed-row quality metrics have 0 nulls
    completed_mask = df_master["appointment_status"] == "Completed"
    quality_cols = [
        "wait_time_minutes",
        "consultation_duration_min",
        "patient_satisfaction_score",
        "doctor_utilization_pct",
    ]
    for qcol in quality_cols:
        assert df_master.loc[completed_mask, qcol].isna().sum() == 0, f"Nulls found in Completed {qcol}!"
        assert df_master.loc[~completed_mask, qcol].notna().sum() == 0, f"Non-nulls found in non-Completed {qcol}!"

    # Verify non-Completed rows have exactly 0 revenue_realized
    assert (df_master.loc[~completed_mask, "revenue_realized"] == 0).all(), "Non-zero realized revenue on non-Completed rows!"

    return df_fact, df_dim, df_master


# ---------------------------------------------------------
# 3. Reusable Denominator-Governed Helper Functions
# ---------------------------------------------------------
def get_resolved_appointments(df: pd.DataFrame) -> pd.DataFrame:
    """Excludes 'Scheduled' appointments per mandatory no-show denominator governance."""
    resolved = df[df["appointment_status"].isin(["Completed", "No-Show", "Cancelled"])].copy()
    assert "Scheduled" not in resolved["appointment_status"].values
    assert len(resolved) == 72652, f"Expected 72,652 resolved rows, got {len(resolved)}"
    return resolved


def get_completed_appointments(df: pd.DataFrame) -> pd.DataFrame:
    """Filters strictly to 'Completed' appointments for quality & realized revenue metrics."""
    completed = df[df["appointment_status"] == "Completed"].copy()
    assert len(completed) == 55275, f"Expected 55,275 completed rows, got {len(completed)}"
    return completed


def compute_no_show_summary(df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    """
    Computes No-Show Rate strictly as:
        Count(No-Show) / Count(Completed + No-Show + Cancelled)
    Explicitly excludes 'Scheduled' rows from the denominator.
    """
    resolved = get_resolved_appointments(df)
    if not group_cols:
        total_resolved = len(resolved)
        no_shows = int((resolved["appointment_status"] == "No-Show").sum())
        completed = int((resolved["appointment_status"] == "Completed").sum())
        cancelled = int((resolved["appointment_status"] == "Cancelled").sum())
        return pd.DataFrame([{
            "resolved_appointments": total_resolved,
            "completed_count": completed,
            "no_show_count": no_shows,
            "cancelled_count": cancelled,
            "no_show_rate_pct": round(no_shows / total_resolved * 100, 2),
            "completion_rate_pct": round(completed / total_resolved * 100, 2),
            "cancellation_rate_pct": round(cancelled / total_resolved * 100, 2),
        }])

    agg = (
        resolved.groupby(group_cols, observed=False)
        .agg(
            resolved_appointments=("appointment_id", "count"),
            completed_count=("appointment_status", lambda s: (s == "Completed").sum()),
            no_show_count=("appointment_status", lambda s: (s == "No-Show").sum()),
            cancelled_count=("appointment_status", lambda s: (s == "Cancelled").sum()),
        )
        .reset_index()
    )
    agg["no_show_rate_pct"] = (agg["no_show_count"] / agg["resolved_appointments"] * 100).round(2)
    agg["completion_rate_pct"] = (agg["completed_count"] / agg["resolved_appointments"] * 100).round(2)
    return agg


if __name__ == "__main__":
    df_fact, df_dim, df_master = load_and_join_data()
    out_path = PROCESSED_DIR / "apollo_master.csv"
    df_master.to_csv(out_path, index=False)

    print("=" * 80)
    print("PHASE 1 GOVERNANCE & RELATIONAL STAR JOIN VERIFIED")
    print("=" * 80)
    print(f"Master Dataset Saved : {out_path} ({df_master.shape[0]:,} rows x {df_master.shape[1]} columns)")
    print(f"Scheduled Excluded   : {(df_master['appointment_status'] == 'Scheduled').sum():,} rows")
    print("\nNetwork-Wide Resolved Baseline (Excluding Scheduled):")
    print(compute_no_show_summary(df_master).to_string(index=False))