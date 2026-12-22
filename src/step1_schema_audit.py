import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------
# 1. Configuration & File Loading (Exact Subfolder Path)
# ---------------------------------------------------------
DATA_DIR = Path("apollo hospitals - Python Project")
FACT_PATH = DATA_DIR / "apollo_appointments_fact.csv"
DIM_PATH = DATA_DIR / "apollo_doctors_dim.csv"

assert FACT_PATH.exists(), f"Missing file: {FACT_PATH.resolve()}"
assert DIM_PATH.exists(), f"Missing file: {DIM_PATH.resolve()}"

df_fact = pd.read_csv(FACT_PATH, keep_default_na=False, na_values=["", "NA", "N/A", "null", "NULL", "nan", "NaN"])
df_dim = pd.read_csv(DIM_PATH, keep_default_na=False, na_values=["", "NA", "N/A", "null", "NULL", "nan", "NaN"])

print("=" * 80)
print("1. SHAPE & PRIMARY KEY ASSERTIONS")
print("=" * 80)
print(f"Fact Table Shape : {df_fact.shape[0]:,} rows x {df_fact.shape[1]} columns")
print(f"Dim Table Shape  : {df_dim.shape[0]:,} rows x {df_dim.shape[1]} columns")

assert df_fact.shape == (75000, 52), f"Unexpected fact shape: {df_fact.shape}"
assert df_dim.shape == (320, 15), f"Unexpected dim shape: {df_dim.shape}"
assert "doctor_id" in df_fact.columns and "doctor_id" in df_dim.columns, "doctor_id column missing!"
assert df_dim["doctor_id"].nunique() == len(df_dim), "Duplicate doctor_id keys detected in dimension table!"

orphaned_doctors = set(df_fact["doctor_id"].dropna()) - set(df_dim["doctor_id"].dropna())
print(f"Unique doctor_id in Fact : {df_fact['doctor_id'].nunique()}")
print(f"Unique doctor_id in Dim  : {df_dim['doctor_id'].nunique()}")
print(f"Orphaned doctor_id keys  : {len(orphaned_doctors)}")
assert len(orphaned_doctors) == 0, f"Found orphaned doctor_id values: {orphaned_doctors}"

# ---------------------------------------------------------
# 2. Exact Column Schema & Null / 'None' Audit
# ---------------------------------------------------------
def audit_dataframe(df: pd.DataFrame, name: str) -> pd.DataFrame:
    records = []
    for idx, col in enumerate(df.columns):
        true_nulls = int(df[col].isna().sum())
        literal_none = int((df[col].astype(str) == "None").sum())
        n_unique = int(df[col].nunique(dropna=True))
        sample_vals = df[col].dropna().unique()[:3].tolist()
        records.append({
            "idx": idx,
            "column_name": col,
            "dtype": str(df[col].dtype),
            "true_nulls": true_nulls,
            "literal_'None'": literal_none,
            "n_unique": n_unique,
            "sample_values": sample_vals
        })
    audit_df = pd.DataFrame(records)
    print(f"\n{'=' * 80}\n{name} — EXACT COLUMN SCHEMA ({len(df.columns)} COLUMNS)\n{'=' * 80}")
    print(audit_df.to_string(index=False))
    return audit_df

fact_audit = audit_dataframe(df_fact, "APOLLO_APPOINTMENTS_FACT")
dim_audit = audit_dataframe(df_dim, "APOLLO_DOCTORS_DIM")

# ---------------------------------------------------------
# 3. Appointment Status & Categorical Domain Verification
# ---------------------------------------------------------
print("\n" + "=" * 80)
print("3. STATUS DISTRIBUTION CHECK")
print("=" * 80)
status_col = [c for c in df_fact.columns if "status" in c.lower()]
print("Candidate status columns:", status_col)
if status_col:
    print(df_fact[status_col[0]].value_counts(dropna=False))