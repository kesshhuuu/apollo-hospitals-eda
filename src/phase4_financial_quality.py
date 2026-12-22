import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from data_pipeline import (
    load_and_join_data,
    get_completed_appointments,
)

# ---------------------------------------------------------
# 1. Setup & Strict Denominator / Scope Governance
# ---------------------------------------------------------
FIG_DIR = Path("outputs/figures")
TABLE_DIR = Path("outputs/tables")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)

_, df_dim, df_master = load_and_join_data()
df_completed = get_completed_appointments(df_master)
df_noshow = df_master[df_master["appointment_status"] == "No-Show"].copy()
df_cancelled = df_master[df_master["appointment_status"] == "Cancelled"].copy()

# Mandatory Mathematical Assertions
assert len(df_completed) == 55275, f"Expected 55,275 Completed rows, got {len(df_completed)}"
assert len(df_noshow) == 11584, f"Expected 11,584 No-Show rows, got {len(df_noshow)}"
assert (df_master.loc[df_master["appointment_status"] != "Completed", "revenue_realized"] == 0).all()
for qcol in ["wait_time_minutes", "consultation_duration_min", "patient_satisfaction_score", "doctor_utilization_pct"]:
    assert df_completed[qcol].isna().sum() == 0, f"Null contamination in Completed {qcol}!"

# ---------------------------------------------------------
# 2. Revenue Leakage & Realized Financial Summary
# ---------------------------------------------------------
realized_rev_total = float(df_completed["revenue_realized"].sum())
noshow_lost_net_rev = float(df_noshow["actual_fee_charged"].sum())
noshow_lost_gross_rev = float(df_noshow["consultation_fee"].sum())
cancelled_lost_net_rev = float(df_cancelled["actual_fee_charged"].sum())

financial_overview = pd.DataFrame([
    {
        "category": "Realized Revenue (Completed Visits)",
        "appointments": len(df_completed),
        "net_amount_inr": round(realized_rev_total, 2),
        "gross_fee_benchmark_inr": round(float(df_completed["consultation_fee"].sum()), 2),
        "avg_per_appointment_inr": round(realized_rev_total / len(df_completed), 2),
    },
    {
        "category": "Direct Revenue Lost to No-Shows",
        "appointments": len(df_noshow),
        "net_amount_inr": round(noshow_lost_net_rev, 2),
        "gross_fee_benchmark_inr": round(noshow_lost_gross_rev, 2),
        "avg_per_appointment_inr": round(noshow_lost_net_rev / len(df_noshow), 2),
    },
    {
        "category": "Foregone Revenue from Cancellations",
        "appointments": len(df_cancelled),
        "net_amount_inr": round(cancelled_lost_net_rev, 2),
        "gross_fee_benchmark_inr": round(float(df_cancelled["consultation_fee"].sum()), 2),
        "avg_per_appointment_inr": round(cancelled_lost_net_rev / len(df_cancelled), 2),
    },
])

# Specialty & Appointment Type Financial Breakdown (Scoped strictly to Completed + No-Show Loss)
spec_rev_completed = (
    df_completed.groupby("specialty", observed=False)
    .agg(
        completed_visits=("appointment_id", "count"),
        realized_revenue_inr=("revenue_realized", "sum"),
        avg_realized_rev_inr=("revenue_realized", "mean"),
        avg_wait_min=("wait_time_minutes", "mean"),
        avg_duration_min=("consultation_duration_min", "mean"),
        avg_satisfaction=("patient_satisfaction_score", "mean"),
        avg_doctor_util_pct=("doctor_utilization_pct", "mean"),
    )
    .reset_index()
)
spec_noshow_loss = (
    df_noshow.groupby("specialty", observed=False)
    .agg(
        no_show_visits=("appointment_id", "count"),
        noshow_revenue_lost_inr=("consultation_fee", "sum"),
    )
    .reset_index()
)
spec_fin_quality = (
    spec_rev_completed.merge(spec_noshow_loss, on="specialty", how="left")
    .sort_values("realized_revenue_inr", ascending=False)
)
for col in ["avg_realized_rev_inr", "avg_wait_min", "avg_duration_min", "avg_satisfaction", "avg_doctor_util_pct"]:
    spec_fin_quality[col] = spec_fin_quality[col].round(2)

appt_type_rev = (
    df_completed.groupby("appointment_type", observed=False)
    .agg(
        completed_visits=("appointment_id", "count"),
        realized_revenue_inr=("revenue_realized", "sum"),
        avg_realized_rev_inr=("revenue_realized", "mean"),
        avg_wait_min=("wait_time_minutes", "mean"),
        avg_satisfaction=("patient_satisfaction_score", "mean"),
    )
    .reset_index()
    .sort_values("realized_revenue_inr", ascending=False)
)
appt_type_rev[["avg_realized_rev_inr", "avg_wait_min", "avg_satisfaction"]] = appt_type_rev[
    ["avg_realized_rev_inr", "avg_wait_min", "avg_satisfaction"]
].round(2)

# ---------------------------------------------------------
# 3. Top Revenue Cities, Payment Mode Mix & Insurance Out-of-Pocket
# ---------------------------------------------------------
city_rev = (
    df_completed.groupby("city", observed=False)
    .agg(
        completed_visits=("appointment_id", "count"),
        realized_revenue_inr=("revenue_realized", "sum"),
        avg_rev_per_visit_inr=("revenue_realized", "mean"),
    )
    .reset_index()
    .sort_values("realized_revenue_inr", ascending=False)
)
city_rev["revenue_share_pct"] = (city_rev["realized_revenue_inr"] / realized_rev_total * 100).round(2)
city_rev["avg_rev_per_visit_inr"] = city_rev["avg_rev_per_visit_inr"].round(2)

payment_mix = (
    df_completed.groupby("payment_mode", observed=False)
    .agg(
        completed_visits=("appointment_id", "count"),
        realized_revenue_inr=("revenue_realized", "sum"),
        avg_ticket_inr=("revenue_realized", "mean"),
    )
    .reset_index()
    .sort_values("completed_visits", ascending=False)
)
payment_mix["visit_share_pct"] = (payment_mix["completed_visits"] / len(df_completed) * 100).round(2)
payment_mix["avg_ticket_inr"] = payment_mix["avg_ticket_inr"].round(2)

insurance_oop = (
    df_completed.groupby(["insurance_coverage", "insurance_provider"], observed=False)
    .agg(
        completed_visits=("appointment_id", "count"),
        avg_actual_fee_inr=("actual_fee_charged", "mean"),
        avg_insurance_covered_inr=("insurance_covered_amount", "mean"),
        avg_out_of_pocket_inr=("patient_out_of_pocket", "mean"),
    )
    .reset_index()
    .sort_values("completed_visits", ascending=False)
)
for col in ["avg_actual_fee_inr", "avg_insurance_covered_inr", "avg_out_of_pocket_inr"]:
    insurance_oop[col] = insurance_oop[col].round(2)

# Statistical test: Out-of-Pocket Insured vs Uninsured (Completed Visits)
oop_insured = df_completed.loc[df_completed["insurance_coverage"] == "Yes", "patient_out_of_pocket"]
oop_uninsured = df_completed.loc[df_completed["insurance_coverage"] == "No", "patient_out_of_pocket"]
u_stat, u_pval = stats.mannwhitneyu(oop_insured, oop_uninsured, alternative="two-sided")

# ---------------------------------------------------------
# 4. Wait Time by Time of Day & Statistical Correlations
# ---------------------------------------------------------
wait_by_tod = (
    df_completed.groupby("time_of_day", observed=False)
    .agg(
        completed_visits=("appointment_id", "count"),
        mean_wait_min=("wait_time_minutes", "mean"),
        median_wait_min=("wait_time_minutes", "median"),
        p90_wait_min=("wait_time_minutes", lambda s: np.percentile(s, 90)),
        mean_satisfaction=("patient_satisfaction_score", "mean"),
    )
    .reset_index()
    .sort_values("mean_wait_min", ascending=False)
)
for col in ["mean_wait_min", "median_wait_min", "p90_wait_min", "mean_satisfaction"]:
    wait_by_tod[col] = wait_by_tod[col].round(2)

# Correlation 1: Consultation Duration vs. Patient Satisfaction (Completed Visits)
r_dur_sat, p_dur_sat = stats.pearsonr(
    df_completed["consultation_duration_min"], df_completed["patient_satisfaction_score"]
)
rho_dur_sat, prho_dur_sat = stats.spearmanr(
    df_completed["consultation_duration_min"], df_completed["patient_satisfaction_score"]
)

# Correlation 2: Wait Time vs. Patient Satisfaction (Completed Visits)
r_wait_sat, p_wait_sat = stats.pearsonr(
    df_completed["wait_time_minutes"], df_completed["patient_satisfaction_score"]
)

# Correlation 3: Doctor Experience vs. Consultation Fee (Joined Doctor Dimension, N=320 doctors)
r_exp_fee, p_exp_fee = stats.pearsonr(df_dim["experience_years"], df_dim["consultation_fee"])
rho_exp_fee, prho_exp_fee = stats.spearmanr(df_dim["experience_years"], df_dim["consultation_fee"])

stats_summary_p4 = pd.DataFrame([
    {
        "hypothesis_test": "Out-of-Pocket: Insured vs. Uninsured (Mann-Whitney U)",
        "statistic": f"U = {u_stat:,.0f}",
        "p_value": f"{u_pval:.4e}",
        "interpretation": f"Mean OOP ₹{oop_insured.mean():,.2f} (Insured) vs. ₹{oop_uninsured.mean():,.2f} (Uninsured)",
    },
    {
        "hypothesis_test": "Consultation Duration vs. Satisfaction Score (Completed)",
        "statistic": f"Pearson r = {r_dur_sat:.4f}, Spearman rho = {rho_dur_sat:.4f}",
        "p_value": f"{p_dur_sat:.4e}",
        "interpretation": "Statistically significant positive relationship" if (p_dur_sat < 0.05 and r_dur_sat > 0) else "Weak/negligible linear correlation",
    },
    {
        "hypothesis_test": "Wait Time Minutes vs. Satisfaction Score (Completed)",
        "statistic": f"Pearson r = {r_wait_sat:.4f}",
        "p_value": f"{p_wait_sat:.4e}",
        "interpretation": "Longer wait times erode patient satisfaction" if (p_wait_sat < 0.05 and r_wait_sat < 0) else "Minimal linear effect",
    },
    {
        "hypothesis_test": "Doctor Experience Years vs. Consultation Fee (320 Doctors)",
        "statistic": f"Pearson r = {r_exp_fee:.4f}, Spearman rho = {rho_exp_fee:.4f}",
        "p_value": f"{p_exp_fee:.4e}",
        "interpretation": "Senior doctors command significantly higher consultation fees" if (p_exp_fee < 0.05 and r_exp_fee > 0) else "Weak fee-experience link",
    },
])

# Save analytical tables
financial_overview.to_csv(TABLE_DIR / "p4_financial_overview.csv", index=False)
spec_fin_quality.to_csv(TABLE_DIR / "p4_specialty_finance_quality.csv", index=False)
city_rev.to_csv(TABLE_DIR / "p4_city_revenue.csv", index=False)
payment_mix.to_csv(TABLE_DIR / "p4_payment_mix.csv", index=False)
insurance_oop.to_csv(TABLE_DIR / "p4_insurance_oop.csv", index=False)
stats_summary_p4.to_csv(TABLE_DIR / "p4_statistical_tests.csv", index=False)

# ---------------------------------------------------------
# 5. High-Resolution Publication Charts (300 DPI)
# ---------------------------------------------------------
# Figure 8: Realized Revenue vs. No-Show Revenue Leakage by Specialty
fig, ax = plt.subplots(figsize=(12, 6))
spec_plot = spec_fin_quality.sort_values("noshow_revenue_lost_inr", ascending=True)
y_pos = np.arange(len(spec_plot))
ax.barh(y_pos, spec_plot["noshow_revenue_lost_inr"] / 1e5, color="#D9534F", label="Direct No-Show Revenue Lost (₹ Lakhs)")
ax.set_yticks(y_pos)
ax.set_yticklabels(spec_plot["specialty"])
ax.set_xlabel("Direct Revenue Lost to No-Shows (₹ Lakhs)")
ax.set_title("Revenue Leakage by Specialty: Direct Fee Loss from No-Show Appointments", fontweight="bold")
for idx, val in enumerate(spec_plot["noshow_revenue_lost_inr"] / 1e5):
    ax.text(val + 0.15, idx, f"₹{val:.2f}L", va="center", fontsize=9)
ax.set_xlim(0, max(spec_plot["noshow_revenue_lost_inr"] / 1e5) * 1.18)
fig.tight_layout()
plt.savefig(FIG_DIR / "fig08_specialty_revenue_leakage.png", dpi=300)
plt.close()

# Figure 9: Top Revenue Cities & Payment Mode Mix
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
sns.barplot(
    data=city_rev.head(10),
    x="realized_revenue_inr",
    y="city",
    hue="city",
    palette="Blues_r",
    legend=False,
    ax=axes[0],
)
axes[0].set_title("Top 10 Apollo Cities by Realized Revenue (₹)", fontweight="bold")
axes[0].set_xlabel("Realized Revenue (INR)")
axes[0].set_ylabel("")

sns.barplot(
    data=payment_mix,
    x="visit_share_pct",
    y="payment_mode",
    hue="payment_mode",
    palette="crest_r",
    legend=False,
    ax=axes[1],
)
axes[1].set_title("Payment Mode Share Across Completed Visits (%)", fontweight="bold")
axes[1].set_xlabel("Share of Completed Visits (%)")
axes[1].set_ylabel("")
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="%.1f%%", padding=4)
axes[1].set_xlim(0, max(payment_mix["visit_share_pct"]) * 1.2)
fig.tight_layout()
plt.savefig(FIG_DIR / "fig09_city_revenue_and_payments.png", dpi=300)
plt.close()

# Figure 10: Doctor Utilisation & Wait Time by Specialty
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
util_sorted = spec_fin_quality.sort_values("avg_doctor_util_pct", ascending=False)
sns.barplot(
    data=util_sorted,
    x="avg_doctor_util_pct",
    y="specialty",
    hue="specialty",
    palette="viridis",
    legend=False,
    ax=axes[0],
)
axes[0].set_title("Average Doctor Utilisation Rate by Specialty (%)", fontweight="bold")
axes[0].set_xlabel("Doctor Utilisation (%)")
axes[0].set_ylabel("")
axes[0].set_xlim(0, 100)

wait_sorted = spec_fin_quality.sort_values("avg_wait_min", ascending=False)
sns.barplot(
    data=wait_sorted,
    x="avg_wait_min",
    y="specialty",
    hue="specialty",
    palette="flare_r",
    legend=False,
    ax=axes[1],
)
axes[1].set_title("Average Patient Wait Time by Specialty (Minutes)", fontweight="bold")
axes[1].set_xlabel("Mean Wait Time (Minutes)")
axes[1].set_ylabel("")
fig.tight_layout()
plt.savefig(FIG_DIR / "fig10_doctor_utilisation_and_waittime.png", dpi=300)
plt.close()

# Figure 11: Doctor Experience vs. Consultation Fee & Wait Time vs. Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.regplot(
    data=df_dim,
    x="experience_years",
    y="consultation_fee",
    scatter_kws={"alpha": 0.45, "color": "#005A8D"},
    line_kws={"color": "#D9534F", "linewidth": 2},
    ax=axes[0],
)
axes[0].set_title(f"Doctor Experience vs. Consultation Fee (r = {r_exp_fee:.2f})", fontweight="bold")
axes[0].set_xlabel("Clinical Experience (Years)")
axes[0].set_ylabel("Consultation Fee (INR ₹)")

wait_bins = df_completed.groupby(pd.cut(df_completed["wait_time_minutes"], bins=10), observed=False).agg(
    mean_wait=("wait_time_minutes", "mean"),
    mean_sat=("patient_satisfaction_score", "mean"),
).dropna()
axes[1].plot(wait_bins["mean_wait"], wait_bins["mean_sat"], marker="o", color="#00A896", linewidth=2.2)
axes[1].set_title(f"Patient Wait Time vs. Satisfaction Score (r = {r_wait_sat:.2f})", fontweight="bold")
axes[1].set_xlabel("Mean Wait Time (Minutes)")
axes[1].set_ylabel("Mean Satisfaction Score (1–5)")
fig.tight_layout()
plt.savefig(FIG_DIR / "fig11_experience_fee_and_satisfaction.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 6. Export Consolidated Phase 4 Report
# ---------------------------------------------------------
report_lines = [
    "=" * 80,
    "PHASE 4: FINANCIAL PERFORMANCE, DOCTOR UTILISATION & SERVICE QUALITY",
    "=" * 80,
    "\n--- 1. NETWORK REVENUE & NO-SHOW LEAKAGE OVERVIEW (INR ₹) ---",
    financial_overview.to_string(index=False),
    "\n--- 2. SPECIALTY REVENUE, LEAKAGE, UTILISATION & QUALITY (COMPLETED SCOPED) ---",
    spec_fin_quality.to_string(index=False),
    "\n--- 3. APPOINTMENT TYPE REVENUE & SERVICE QUALITY (COMPLETED SCOPED) ---",
    appt_type_rev.to_string(index=False),
    "\n--- 4. TOP REVENUE CITIES (15-CITY NETWORK, COMPLETED SCOPED) ---",
    city_rev.to_string(index=False),
    "\n--- 5. PAYMENT MODE MIX (COMPLETED SCOPED) ---",
    payment_mix.to_string(index=False),
    "\n--- 6. INSURANCE COVERAGE & OUT-OF-POCKET IMPACT (COMPLETED SCOPED) ---",
    insurance_oop.to_string(index=False),
    "\n--- 7. WAIT TIME & SATISFACTION BY TIME OF DAY (COMPLETED SCOPED) ---",
    wait_by_tod.to_string(index=False),
    "\n--- 8. STATISTICAL CORRELATIONS & HYPOTHESIS TESTS ---",
    stats_summary_p4.to_string(index=False),
]

full_report = "\n".join(report_lines)
Path("outputs/phase4_report.txt").write_text(full_report, encoding="utf-8")
print(full_report)