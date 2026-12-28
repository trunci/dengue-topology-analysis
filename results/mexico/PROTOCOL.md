# Protocol — external validation of a reduced dengue death score in Mexico

Written 2026-12-28 before any Mexican outcome was analysed by us. (Known beforehand, from a
feasibility scan: column names, record counts and death counts per year.)

- **Data:** Mexico, Dirección General de Epidemiología, open dengue files; one snapshot per year
  2020–2026 (first January release of the following year; 2024: 19 Dec 2024; 2026: 14 Dec 2026).
- **Cohort:** cases not discarded (probable + confirmed), valid age 0–110 and sex.
- **Outcome:** DEFUNCION (1 = died, 2 = did not).
- **Model:** the Mexican file has no symptoms. A reduced model is fitted on Brazil 2015–2021
  (records ticking ≥ 5 comorbidities excluded) with only items present in both countries: seven
  age bands, sex, diabetes, hypertension, chronic kidney disease, liver disease (Mexico:
  cirrhosis) and peptic ulcer disease. It is frozen, checked on Brazil 2022–2026, then applied
  unchanged to Mexico. HEMORRAGICOS and INMUNOSUPR have no clean Brazilian equivalent and are
  not used. Codes assumed 1 = yes, 2 = no; sex coding checked against pregnancy.
- **Criteria:** (M1) AUC ≥ 0.75 with CI lower > 0.72; (M2) calibration slope 0.7–1.3;
  (M3) gain over age + sex > 0 with CI above 0. Observed/expected deaths is reported but not a
  criterion: lethality differs between the two surveillance systems.
- **Also reported:** by year; ambulatory vs hospitalised; confirmed only; all records including
  discarded; integer-point version.
- **Limit stated in advance:** this validates the age–sex–comorbidity backbone of the score, not
  the full score.
