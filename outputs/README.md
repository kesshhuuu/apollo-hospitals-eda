# Apollo Hospitals: Appointment No-Show, Patient Engagement & Revenue Leakage Engine

[![Python: 3.10+ | Pandas | SciPy | Seaborn](https://img.shields.io/badge/Python-3.10%2B%20%7C%20Pandas%20%7C%20SciPy%20%7C%20Seaborn-3776AB.svg)](https://github.com/)
[![Domain: Healthcare & Clinical Operations](https://img.shields.io/badge/Domain-Healthcare%20%26%20Clinical%20Operations-005A8D.svg)](https://github.com/)
[![Governance: Denominator & Scope Verified](https://img.shields.io/badge/Governance-100%25%20Verified-00A896.svg)](https://github.com/)

---

## Executive Summary & Clinical Operations Thesis

High outpatient appointment no-show rates distort physician capacity planning, erode realized clinical revenue, and delay preventive care across multi-city hospital networks. Evaluating outpatient operations without strict denominator and status governance introduces severe analytical distortion—such as artificially depressing no-show percentages with unresolved future bookings or skewing wait-time and revenue averages with zeroed non-completed records.

This repository implements an end-to-end clinical operations analytics pipeline for **Apollo Hospitals** across **75,000 outpatient appointments** and **320 physicians** spanning **15 Indian cities**, **14 clinical specialties**, **3 consultation modes** (In-Clinic, Video Consult, Home Visit), and **5 booking channels** (Apollo App, Website, Call Centre, Walk-In, Partner Apps).

### Core Analytical Findings (2022–2024)
* **Network Outcome Baseline (`72,652` Resolved Visits; `2,348` Scheduled Excluded):** **76.08%** Completed (`55,275`), **15.94%** No-Show (`11,584`), and **7.97%** Cancelled (`5,793`).
* **Direct Revenue Leakage:** While `55,275` completed visits generated **₹7.39 Cr (`₹7,38,93,798`)** in realized net revenue (`₹1,336.84`/visit), `11,584` no-show appointments erased **₹1.97 Cr (`₹1,97,25,460`)** in gross booked consultation fees—led by **Dermatology (`₹26.03L`)**, **General Physician (`₹24.76L`)**, and **Psychiatry (`₹23.37L`)**.
* **Multi-Touch Reminder Lift ($\chi^2 = 2104.43, p < 0.0001$):** Unreminded bookings experience a **30.16%** no-show rate, whereas a 3-touch cadence (`SMS + WhatsApp + Call`) cuts dropout to **11.41%** (**-18.75 pp / -62.17% relative reduction**).
* **Consultation Mode & Specialty Risk:** **Home Visits (`26.25%`)** and **Video Consults (`21.06%`)** exhibit substantially higher dropout than **In-Clinic (`12.18%`)** visits ($\chi^2 = 1572.62, V = 0.1471$). **Psychiatry (`24.52%`)** and **Dermatology (`21.25%`)** lead specialty attrition, while **Neurology (`10.69%`)** and **Paediatrics (`12.22%`)** achieve ~80% completion.
* **First-Visit Cliff & Repeat Offenders:** First-time resolved bookings (`9,182` rows) defaulted at **66.78%** (`6,132` no-shows, `3,050` cancellations), compared to **8.59%** no-shows among repeat patients ($\chi^2 = 20264.17, V = 0.5281$). Patients with `3+` prior no-shows default at **32.68%**.
* **Insurance Out-of-Pocket Relief ($U = 153,111,432, p < 0.0001$):** Insurance coverage lowers average patient out-of-pocket spend by **45.0%** (`₹859.18` Insured vs. `₹1,562.82` Uninsured).

---

## Data Architecture & Denominator Governance

```text
[ Raw Relational Tables ]
  ├── apollo_appointments_fact.csv (75,000 rows x 52 cols | PK: appointment_id, FK: doctor_id)
  └── apollo_doctors_dim.csv       (320 rows x 15 cols    | PK: doctor_id)
         │
         ▼  LEFT JOIN on doctor_id (Many-to-One, 0 Orphaned Keys)
[ Master Analytical Dataset (75,000 rows x 67 cols) ]
         │
         ├──► [ Denominator Filter 1: Resolved Visits (N = 72,652) ]
         │      • Excludes 2,348 'Scheduled' rows
         │      • No-Show Rate = No-Show / (Completed + No-Show + Cancelled) = 15.94%
         │
         ├──► [ Denominator Filter 2: Completed Visits (N = 55,275) ]
         │      • Scopes wait_time_minutes, consultation_duration_min,
         │        patient_satisfaction_score, doctor_utilization_pct & revenue_realized
         │
         └──► [ Semantic 'None' Preservation ]
                • Preserves literal 'None' in patient_chronic_condition (28,038),
                  membership_type (58,225), insurance_provider (51,512), cancellation_reason (69,207)

