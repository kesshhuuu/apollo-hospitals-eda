import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from data_pipeline import (
    load_and_join_data,
    get_resolved_appointments,
    compute_no_show_summary,
)

# ---------------------------------------------------------
# 1. Setup & Denominator-Governed Data Load
# ---------------------------------------------------------
FIG_DIR = Path("outputs/figures")
TABLE_DIR = Path("outputs/tables")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)

_, _, df_master = load_and_join_data()
df_resolved = get_resolved_appointments(df_master)

# Verify literal 'None' preservation in categorical engagement/clinical columns
for col in ["patient_chronic_condition", "membership_type"]:
    assert df_resolved[col].isna().sum() == 0, f"Unexpected NaN in {col}"
    assert (df_resolved[col] == "None").sum() > 0, f"Literal 'None' missing in {col}"

def chi2_report(df: pd.DataFrame, col: str) -> dict:
    ct = pd.crosstab(df[col], df["no_show_flag"])
    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
    n = ct.sum().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    return {
        "feature": col,
        "chi2_stat": round(float(chi2), 2),
        "dof": int(dof),
        "p_value": f"{p_val:.4e}",
        "cramers_v": round(float(cramers_v), 4),
        "significant_005": bool(p_val < 0.05),
    }

# ---------------------------------------------------------
# 2. Reminder Efficacy & Multi-Touch Lift
# ---------------------------------------------------------
reminder_type_summary = compute_no_show_summary(
    df_master, ["reminder_type", "reminders_sent"]
).sort_values("no_show_rate_pct", ascending=False)

reminder_clean_summary = compute_no_show_summary(
    df_master, ["reminder_type"]
).sort_values("no_show_rate_pct", ascending=False)

# Compute percentage-point and relative lift vs. highest-risk / no-reminder baseline
baseline_row = reminder_clean_summary.iloc[0]
baseline_rate = float(baseline_row["no_show_rate_pct"])
reminder_clean_summary["pp_reduction_vs_baseline"] = (
    reminder_clean_summary["no_show_rate_pct"] - baseline_rate
).round(2)
reminder_clean_summary["relative_lift_pct"] = (
    (reminder_clean_summary["no_show_rate_pct"] - baseline_rate) / baseline_rate * 100
).round(2)

# ---------------------------------------------------------
# 3. Prior No-Show History, Loyalty Membership & Repeat Retention
# ---------------------------------------------------------
df_master["prior_noshow_bucket"] = pd.cut(
    df_master["patient_prior_no_shows"],
    bins=[-1, 0, 1, 2, 10],
    labels=["0 Prior No-Shows", "1 Prior No-Show", "2 Prior No-Shows", "3+ Prior No-Shows"],
)
prior_noshow_summary = compute_no_show_summary(df_master, ["prior_noshow_bucket"])

membership_summary = compute_no_show_summary(
    df_master, ["apollo_member", "membership_type"]
).sort_values("no_show_rate_pct", ascending=False)

repeat_summary = compute_no_show_summary(
    df_master, ["repeat_visit"]
).sort_values("no_show_rate_pct", ascending=False)

# ---------------------------------------------------------
# 4. Demographic, Chronic Condition & Visit Reason Segmentation
# ---------------------------------------------------------
age_group_summary = compute_no_show_summary(df_master, ["age_group"]).sort_values(
    "no_show_rate_pct", ascending=False
)
gender_summary = compute_no_show_summary(df_master, ["patient_gender"]).sort_values(
    "no_show_rate_pct", ascending=False
)
chronic_summary = compute_no_show_summary(
    df_master, ["patient_chronic_condition"]
).sort_values("no_show_rate_pct", ascending=False)

visit_reason_summary = compute_no_show_summary(df_master, ["visit_reason"]).sort_values(
    "no_show_rate_pct", ascending=False
)

# ---------------------------------------------------------
# 5. Specialty Age Distributions (Paediatrics, Gynaecology, Psychiatry)
# ---------------------------------------------------------
target_specialties = ["Paediatrics", "Gynaecology", "Psychiatry"]
spec_age_df = df_master[df_master["specialty"].isin(target_specialties)].copy()
spec_age_stats = (
    spec_age_df.groupby("specialty")["patient_age"]
    .agg(
        total_bookings="count",
        mean_age=lambda s: round(s.mean(), 1),
        median_age=lambda s: round(s.median(), 1),
        iqr_25=lambda s: round(s.quantile(0.25), 1),
        iqr_75=lambda s: round(s.quantile(0.75), 1),
        min_age="min",
        max_age="max",
    )
    .reset_index()
)

# ---------------------------------------------------------
# 6. Chi-Square Hypothesis Testing Suite
# ---------------------------------------------------------
df_resolved_enriched = get_resolved_appointments(df_master)
chi2_p3 = pd.DataFrame([
    chi2_report(df_resolved_enriched, col)
    for col in [
        "reminder_type",
        "prior_noshow_bucket",
        "apollo_member",
        "membership_type",
        "repeat_visit",
        "age_group",
        "patient_gender",
        "patient_chronic_condition",
        "visit_reason",
    ]
])

# Save analytical tables
reminder_clean_summary.to_csv(TABLE_DIR / "p3_reminder_efficacy.csv", index=False)
prior_noshow_summary.to_csv(TABLE_DIR / "p3_prior_noshow_lift.csv", index=False)
membership_summary.to_csv(TABLE_DIR / "p3_membership_retention.csv", index=False)
chronic_summary.to_csv(TABLE_DIR / "p3_chronic_condition.csv", index=False)
visit_reason_summary.to_csv(TABLE_DIR / "p3_visit_reason.csv", index=False)
spec_age_stats.to_csv(TABLE_DIR / "p3_specialty_age_stats.csv", index=False)
chi2_p3.to_csv(TABLE_DIR / "p3_chi2_tests.csv", index=False)

# ---------------------------------------------------------
# 7. High-Resolution Publication Figures (300 DPI)
# ---------------------------------------------------------
# Figure 5: Reminder Efficacy & Prior No-Show Behavioral Risk
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.barplot(
    data=reminder_clean_summary,
    x="no_show_rate_pct",
    y="reminder_type",
    hue="reminder_type",
    palette="Blues_r",
    legend=False,
    ax=axes[0],
)
axes[0].axvline(15.94, color="#D9534F", linestyle="--", linewidth=1.2)
axes[0].set_title("No-Show Rate by Reminder Cadence (%)", fontweight="bold")
axes[0].set_xlabel("No-Show Rate (%)")
axes[0].set_ylabel("")
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.2f%%", padding=4)
axes[0].set_xlim(0, max(reminder_clean_summary["no_show_rate_pct"]) * 1.22)

sns.barplot(
    data=prior_noshow_summary,
    x="prior_noshow_bucket",
    y="no_show_rate_pct",
    hue="prior_noshow_bucket",
    palette="Reds",
    legend=False,
    ax=axes[1],
)
axes[1].axhline(15.94, color="#005A8D", linestyle="--", linewidth=1.2)
axes[1].set_title("Repeat Offender Risk: Prior No-Shows vs. Current Dropout", fontweight="bold")
axes[1].set_xlabel("Historical Patient No-Shows")
axes[1].set_ylabel("No-Show Rate (%)")
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="%.2f%%", padding=3)
axes[1].set_ylim(0, max(prior_noshow_summary["no_show_rate_pct"]) * 1.2)
fig.tight_layout()
plt.savefig(FIG_DIR / "fig05_reminder_and_prior_noshow.png", dpi=300)
plt.close()

# Figure 6: Loyalty Membership, Repeat Status & Chronic Condition Impact
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.barplot(
    data=membership_summary,
    x="no_show_rate_pct",
    y="membership_type",
    hue="membership_type",
    palette="crest_r",
    legend=False,
    ax=axes[0],
)
axes[0].axvline(15.94, color="#D9534F", linestyle="--", linewidth=1.2)
axes[0].set_title("No-Show Rate by Apollo Membership Tier (%)", fontweight="bold")
axes[0].set_xlabel("No-Show Rate (%)")
axes[0].set_ylabel("")
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.2f%%", padding=4)
axes[0].set_xlim(0, max(membership_summary["no_show_rate_pct"]) * 1.22)

sns.barplot(
    data=chronic_summary,
    x="no_show_rate_pct",
    y="patient_chronic_condition",
    hue="patient_chronic_condition",
    palette="mako_r",
    legend=False,
    ax=axes[1],
)
axes[1].axvline(15.94, color="#D9534F", linestyle="--", linewidth=1.2)
axes[1].set_title("No-Show Rate by Chronic Condition Status (%)", fontweight="bold")
axes[1].set_xlabel("No-Show Rate (%)")
axes[1].set_ylabel("")
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="%.2f%%", padding=4)
axes[1].set_xlim(0, max(chronic_summary["no_show_rate_pct"]) * 1.22)
fig.tight_layout()
plt.savefig(FIG_DIR / "fig06_membership_and_chronic.png", dpi=300)
plt.close()

# Figure 7: Age Distributions for Paediatrics, Gynaecology & Psychiatry
fig, ax = plt.subplots(figsize=(10, 5))
sns.violinplot(
    data=spec_age_df,
    x="specialty",
    y="patient_age",
    hue="specialty",
    palette=["#00A896", "#F28F3B", "#005A8D"],
    inner="box",
    legend=False,
    ax=ax,
)
ax.set_title("Patient Age Distribution: Paediatrics, Gynaecology & Psychiatry", fontweight="bold")
ax.set_xlabel("Clinical Specialty")
ax.set_ylabel("Patient Age (Years)")
fig.tight_layout()
plt.savefig(FIG_DIR / "fig07_specialty_age_distributions.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 8. Export Consolidated Phase 3 Report
# ---------------------------------------------------------
report_lines = [
    "=" * 80,
    "PHASE 3: REMINDER EFFICACY, ENGAGEMENT & DEMOGRAPHIC SEGMENTATION",
    "=" * 80,
    "\n--- 1. REMINDER TYPE EFFICACY & LIFT ---",
    reminder_clean_summary.to_string(index=False),
    "\n--- 2. PRIOR NO-SHOW HISTORY PREDICTIVE POWER ---",
    prior_noshow_summary.to_string(index=False),
    "\n--- 3. APOLLO MEMBERSHIP & REPEAT PATIENT RETENTION ---",
    membership_summary.to_string(index=False),
    "",
    repeat_summary.to_string(index=False),
    "\n--- 4. DEMOGRAPHIC & CHRONIC CONDITION SEGMENTATION ---",
    age_group_summary.to_string(index=False),
    "",
    gender_summary.to_string(index=False),
    "",
    chronic_summary.to_string(index=False),
    "\n--- 5. VISIT REASON NO-SHOW RANKING ---",
    visit_reason_summary.to_string(index=False),
    "\n--- 6. SPECIALTY AGE DISTRIBUTIONS (PAEDIATRICS, GYNAECOLOGY, PSYCHIATRY) ---",
    spec_age_stats.to_string(index=False),
    "\n--- 7. CHI-SQUARE STATISTICAL SIGNIFICANCE SUITE ---",
    chi2_p3.to_string(index=False),
]

full_report = "\n".join(report_lines)
Path("outputs/phase3_report.txt").write_text(full_report, encoding="utf-8")
print(full_report)