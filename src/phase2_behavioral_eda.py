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
# 1. Setup & Publication Visual Theme
# ---------------------------------------------------------
FIG_DIR = Path("outputs/figures")
TABLE_DIR = Path("outputs/tables")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
APOLLO_PALETTE = ["#005A8D", "#00A896", "#F28F3B", "#D9534F", "#6C757D"]

_, _, df_master = load_and_join_data()
df_resolved = get_resolved_appointments(df_master)

# Mathematical assertion: verify exact denominator governance
assert len(df_resolved) == 72652
assert "Scheduled" not in df_resolved["appointment_status"].unique()

def chi2_independence_report(df: pd.DataFrame, feature_col: str) -> dict:
    """Runs Pearson Chi-Square test of independence between feature_col and no_show_flag."""
    ct = pd.crosstab(df[feature_col], df["no_show_flag"])
    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
    n = ct.sum().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    return {
        "feature": feature_col,
        "chi2_stat": round(float(chi2), 2),
        "dof": int(dof),
        "p_value": f"{p_val:.4e}",
        "cramers_v": round(float(cramers_v), 4),
        "significant_005": bool(p_val < 0.05),
    }

# ---------------------------------------------------------
# 2. Temporal Trends (2022–2024 Monthly & Quarterly)
# ---------------------------------------------------------
quarterly_summary = compute_no_show_summary(
    df_master, ["appointment_year", "appointment_quarter"]
).sort_values(["appointment_year", "appointment_quarter"])

monthly_summary = compute_no_show_summary(
    df_master, ["appointment_year_month"]
).sort_values("appointment_year_month")

# ---------------------------------------------------------
# 3. Channel, Appointment Type, Time-of-Day & Weekend Risk
# ---------------------------------------------------------
channel_summary = compute_no_show_summary(df_master, ["booking_channel"]).sort_values(
    "no_show_rate_pct", ascending=False
)
appt_type_summary = compute_no_show_summary(df_master, ["appointment_type"]).sort_values(
    "no_show_rate_pct", ascending=False
)
tod_summary = compute_no_show_summary(df_master, ["time_of_day"]).sort_values(
    "no_show_rate_pct", ascending=False
)

df_master["is_weekend"] = np.where(
    df_master["appointment_day_of_week"].isin([5, 6]), "Weekend (Sat-Sun)", "Weekday (Mon-Fri)"
)
weekend_summary = compute_no_show_summary(df_master, ["is_weekend"]).sort_values(
    "no_show_rate_pct", ascending=False
)

# ---------------------------------------------------------
# 4. Specialty & 15-City Network Rankings
# ---------------------------------------------------------
specialty_summary = compute_no_show_summary(df_master, ["specialty"]).sort_values(
    "no_show_rate_pct", ascending=False
)
city_summary = compute_no_show_summary(df_master, ["city", "patient_city_tier"]).sort_values(
    "no_show_rate_pct", ascending=False
)

# ---------------------------------------------------------
# 5. Booking Lead-Time Decay Curve (0 to 30 Days)
# ---------------------------------------------------------
df_master["lead_time_bucket"] = pd.cut(
    df_master["booking_lead_days"],
    bins=[-1, 0, 2, 7, 14, 30],
    labels=["Same-Day (0d)", "1–2 Days", "3–7 Days", "8–14 Days", "15–30 Days"],
)
lead_bucket_summary = compute_no_show_summary(df_master, ["lead_time_bucket"])
lead_exact_summary = compute_no_show_summary(df_master, ["booking_lead_days"]).sort_values(
    "booking_lead_days"
)

# ---------------------------------------------------------
# 6. Statistical Hypothesis Testing (Chi-Square Suite)
# ---------------------------------------------------------
df_resolved_enriched = get_resolved_appointments(df_master)
chi2_results = pd.DataFrame([
    chi2_independence_report(df_resolved_enriched, col)
    for col in [
        "booking_channel",
        "appointment_type",
        "specialty",
        "city",
        "time_of_day",
        "is_weekend",
        "lead_time_bucket",
    ]
])

# Save analytical summary tables
quarterly_summary.to_csv(TABLE_DIR / "p2_quarterly_trends.csv", index=False)
channel_summary.to_csv(TABLE_DIR / "p2_channel_summary.csv", index=False)
specialty_summary.to_csv(TABLE_DIR / "p2_specialty_summary.csv", index=False)
city_summary.to_csv(TABLE_DIR / "p2_city_summary.csv", index=False)
lead_bucket_summary.to_csv(TABLE_DIR / "p2_lead_time_summary.csv", index=False)
chi2_results.to_csv(TABLE_DIR / "p2_chi2_tests.csv", index=False)

# ---------------------------------------------------------
# 7. Generate High-Resolution Publication Charts (300 DPI)
# ---------------------------------------------------------
# Figure 1: 2022-2024 Monthly No-Show Rate & Volume Trend
fig, ax1 = plt.subplots(figsize=(13, 5))
ax2 = ax1.twinx()
ax1.bar(
    monthly_summary["appointment_year_month"],
    monthly_summary["resolved_appointments"],
    color="#DCE8F2",
    label="Resolved Appointments",
)
ax2.plot(
    monthly_summary["appointment_year_month"],
    monthly_summary["no_show_rate_pct"],
    color="#D9534F",
    marker="o",
    linewidth=2.2,
    label="No-Show Rate (%)",
)
ax2.axhline(15.94, color="#005A8D", linestyle="--", linewidth=1.2, label="Network Avg (15.94%)")
ax1.set_ylabel("Resolved Appointments", color="#005A8D")
ax2.set_ylabel("No-Show Rate (%)", color="#D9534F")
ax2.set_ylim(0, max(monthly_summary["no_show_rate_pct"]) * 1.35)
ax1.set_xticks(range(0, len(monthly_summary), 3))
ax1.set_xticklabels(monthly_summary["appointment_year_month"].iloc[::3], rotation=45)
plt.title("Apollo Hospitals (2022–2024): Monthly Appointment Volume vs. No-Show Rate", fontweight="bold")
fig.tight_layout()
plt.savefig(FIG_DIR / "fig01_monthly_noshow_trend.png", dpi=300)
plt.close()

# Figure 2: Channel & Appointment Type No-Show Risk Comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.barplot(
    data=channel_summary,
    x="no_show_rate_pct",
    y="booking_channel",
    hue="booking_channel",
    palette="Blues_r",
    legend=False,
    ax=axes[0],
)
axes[0].axvline(15.94, color="#D9534F", linestyle="--", linewidth=1.2)
axes[0].set_title("No-Show Rate by Booking Channel (%)", fontweight="bold")
axes[0].set_xlabel("No-Show Rate (%)")
axes[0].set_ylabel("")
for container in axes[0].containers:
    axes[0].bar_label(container, fmt="%.2f%%", padding=4)
axes[0].set_xlim(0, max(channel_summary["no_show_rate_pct"]) * 1.2)

sns.barplot(
    data=appt_type_summary,
    x="no_show_rate_pct",
    y="appointment_type",
    hue="appointment_type",
    palette="crest_r",
    legend=False,
    ax=axes[1],
)
axes[1].axvline(15.94, color="#D9534F", linestyle="--", linewidth=1.2)
axes[1].set_title("No-Show Rate by Consultation Mode (%)", fontweight="bold")
axes[1].set_xlabel("No-Show Rate (%)")
axes[1].set_ylabel("")
for container in axes[1].containers:
    axes[1].bar_label(container, fmt="%.2f%%", padding=4)
axes[1].set_xlim(0, max(appt_type_summary["no_show_rate_pct"]) * 1.2)
fig.tight_layout()
plt.savefig(FIG_DIR / "fig02_channel_and_mode_noshow.png", dpi=300)
plt.close()

# Figure 3: Specialty & City No-Show Rankings
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
sns.barplot(
    data=specialty_summary,
    x="no_show_rate_pct",
    y="specialty",
    hue="specialty",
    palette="flare_r",
    legend=False,
    ax=axes[0],
)
axes[0].axvline(15.94, color="#005A8D", linestyle="--", linewidth=1.2)
axes[0].set_title("No-Show Rate Across 14 Specialties (%)", fontweight="bold")
axes[0].set_xlabel("No-Show Rate (%)")
axes[0].set_ylabel("")

sns.barplot(
    data=city_summary,
    x="no_show_rate_pct",
    y="city",
    hue="city",
    palette="crest_r",
    legend=False,
    ax=axes[1],
)
axes[1].axvline(15.94, color="#D9534F", linestyle="--", linewidth=1.2)
axes[1].set_title("No-Show Rate Across 15 Apollo Cities (%)", fontweight="bold")
axes[1].set_xlabel("No-Show Rate (%)")
axes[1].set_ylabel("")
fig.tight_layout()
plt.savefig(FIG_DIR / "fig03_specialty_and_city_noshow.png", dpi=300)
plt.close()

# Figure 4: Booking Lead-Time Decay Curve
fig, ax = plt.subplots(figsize=(10, 5))
sns.lineplot(
    data=lead_exact_summary,
    x="booking_lead_days",
    y="no_show_rate_pct",
    marker="o",
    color="#005A8D",
    linewidth=2.3,
    ax=ax,
)
ax.axhline(15.94, color="#D9534F", linestyle="--", linewidth=1.2, label="Network Avg (15.94%)")
ax.set_title("Booking Lead-Time Decay Curve: No-Show Rate vs. Days in Advance", fontweight="bold")
ax.set_xlabel("Booking Lead Time (Days Before Appointment)")
ax.set_ylabel("No-Show Rate (%)")
ax.legend()
fig.tight_layout()
plt.savefig(FIG_DIR / "fig04_lead_time_decay.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 8. Print Executive Summary Tables to Console / File
# ---------------------------------------------------------
report_lines = [
    "=" * 80,
    "PHASE 2: BUSINESS OVERVIEW & NO-SHOW BEHAVIOURAL ANALYSIS",
    "=" * 80,
    "\n--- 1. QUARTERLY PERFORMANCE (2022-2024) ---",
    quarterly_summary.to_string(index=False),
    "\n--- 2. BOOKING CHANNEL MIX & NO-SHOW RATE ---",
    channel_summary.to_string(index=False),
    "\n--- 3. APPOINTMENT TYPE & TIME-OF-DAY / WEEKEND RISK ---",
    appt_type_summary.to_string(index=False),
    "",
    tod_summary.to_string(index=False),
    "",
    weekend_summary.to_string(index=False),
    "\n--- 4. SPECIALTY NO-SHOW RANKING (14 SPECIALTIES) ---",
    specialty_summary.to_string(index=False),
    "\n--- 5. CITY NO-SHOW RANKING (15 CITIES) ---",
    city_summary.to_string(index=False),
    "\n--- 6. BOOKING LEAD-TIME BUCKET DECAY ---",
    lead_bucket_summary.to_string(index=False),
    "\n--- 7. CHI-SQUARE STATISTICAL SIGNIFICANCE SUITE ---",
    chi2_results.to_string(index=False),
]

full_report = "\n".join(report_lines)
Path("outputs/phase2_report.txt").write_text(full_report, encoding="utf-8")
print(full_report)