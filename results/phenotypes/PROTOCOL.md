# Clinical phenotypes of dengue via Mapper — protocol (written before any analysis, 2026-12-28)

## Question
Do topological (Mapper) phenotypes built from the symptoms and comorbidities recorded at
notification form reproducible, clinically meaningful risk groups for death from dengue?

## Data
SINAN dengue notifications 2014–2026 (OpenDataSUS). Cohort: probable cases (CLASSI_FIN ≠ 5)
with the symptom and comorbidity block fully answered, valid age (0–110) and sex.
- Inputs (available at notification): 14 symptoms, 7 comorbidities, age, sex.
- Excluded as inputs (leakage): warning-sign and severity fields, final classification,
  hospitalisation, lab results.
- Primary outcome: death from dengue (EVOLUCAO = 2) vs cure (EVOLUCAO = 1). Other outcome codes
  excluded; sensitivity analysis counts them as survivors.
- Secondary outcomes: severe dengue (CLASSI_FIN = 12); hospitalisation (HOSPITALIZ 1 vs 2).

## Split
- Development: seasons 2014–2021. All tuning happens here.
- Confirmation: seasons 2022–2026. Run once with everything frozen.

## Method
- Profile = 21 binary items + age band (0–4, 5–14, 15–29, 30–44, 45–59, 60–74, 75+).
- Mapper: lens = first two principal components of the standardised items + age (fitted on
  development); cover = n×n intervals with fractional overlap g; clustering = DBSCAN (Hamming
  on items + scaled age) within each cover element, weighted by patient counts.
- Parameters chosen from a fixed grid (n ∈ {8, 12, 16}, g ∈ {0.3, 0.5}) by **bootstrap stability
  only** (adjusted Rand index over resampled development data). Outcomes are never used to tune.
- Phenotypes = Louvain communities of the Mapper graph; each profile takes the phenotype holding
  most of its patients; profiles unseen in development take the nearest seen profile's phenotype.
- Comparators with the same number of groups K: latent class analysis (Bernoulli mixture),
  k-means. Risk comparators: logistic model on age band + sex + number of comorbidities
  ("simple"), and gradient boosting on all raw inputs ("ceiling").

## Pre-specified criteria (evaluated on confirmation seasons)
- **E1 reproducibility.** Spearman ρ ≥ 0.8 between phenotype death risk in development and in
  confirmation; phenotype prevalence ρ ≥ 0.8.
- **E2 meaning beyond age.** Adding phenotype to the simple model raises AUC by ≥ 0.01 (bootstrap
  95% CI above 0), and at least one phenotype with ≥ 0.5% of patients has an adjusted odds ratio
  ≥ 2 (lower CI bound > 1.5) relative to the largest phenotype.
- **E3 topology vs simpler clustering.** AUC of phenotype label alone: Mapper minus LCA and Mapper
  minus k-means, bootstrap 95% CI. Reported either way.
- **E4 stability.** Bootstrap adjusted Rand index, Mapper vs LCA vs k-means. Reported either way.

**Positive result** = E1 and E2 both met. Whether topology beats simpler clustering (E3, E4) is
reported separately and honestly; a paper can stand on E1 + E2 only if E3/E4 are not worse.

## Replication
Same frozen procedure on chikungunya (development 2016–2021, confirmation 2022–2026), outcomes
death and hospitalisation. Secondary; reported whatever the result.

## If negative
Move to one adjacent idea, added to this file before it is run.

## Deviation 1 (before any analysis)
The 2016 chikungunya file has no symptom fields. Chikungunya development window is 2017–2021.

## Deviation 2 (before any analysis)
Dengue symptom fields are empty before 2015. Dengue development window is 2015–2021.

## Implementation details fixed before running (outcome-free)
- Distance between profiles: number of differing items + number of age-band steps (L1).
  DBSCAN radius 1, core weight ≥ 50 patients. Lens coordinates rank-transformed (patient-weighted).
- Guards on the parameter grid: a setting is eligible only if it yields ≥ 4 phenotypes and the
  largest holds ≤ 60% of patients. Phenotypes with < 0.1% of development patients are merged
  into the nearest larger one. Among eligible settings the most bootstrap-stable is used.
- Sex is not part of the profile; it enters only the risk models.

## Development outcome for the Mapper phenotypes (2026-12-28)
Dengue, development seasons: K = 31; bootstrap ARI 0.96 (LCA 0.60, k-means 0.64);
simple + Mapper minus simple = +0.007 AUC for death (below the 0.01 bar); Mapper labels carry
less death-risk information than LCA or k-means labels. Confirmation is run once as frozen.

## Adjacent idea A1 — topography of the death-risk landscape
(written before the confirmation output above was read; development = 2015–2021 only)

**Idea.** The unsupervised lens groups patients by how many symptoms they report, which is not
where the risk is. Instead, treat death risk as a height function on the space of clinical
profiles and ask a topological question: is high risk one connected region, or several
separate "peaks" — distinct clinical presentations that each lead to death?

**Method (fixed).**
- Height: predicted death risk from gradient boosting on the 21 items + age band, trained on
  development seasons only.
- Space: profiles observed in development with ≥ 20 patients, joined when they differ by one
  item or one age-band step.
- High-risk region: profiles with predicted risk ≥ 5× the overall development death risk.
  **Risk modes** = connected components of that region holding ≥ 0.05% of development patients.
  Robustness: the same count at 3× and 10×, and the persistence of each peak in the merge tree
  (log-odds scale).
- Confirmation patients: profile gets its mode if seen; unseen profiles with predicted risk
  ≥ 5× join the mode of an adjacent seen profile, otherwise "other high risk".

**Criteria (confirmation seasons 2022–2026, one run).**
- A1-E1 reproducible risk: every mode has observed death risk ≥ 3× the overall confirmation
  risk, with the 95% CI lower bound above 2×.
- A1-E2 distinct presentations: at least two modes meet A1-E1, and each pair differs by ≥ 30
  percentage points in at least one item or in the share aged 60+.
- Reported either way: number of modes at 3×/5×/10×, share of all deaths captured, agreement
  with k-means on the same high-risk patients, notification delay by mode (information-bias
  check: forms for fatal cases may be completed retrospectively).

**Positive result** = A1-E1 and A1-E2 both met.

## A1 development outcome (2026-12-28)
Dengue, death: the high-risk region is **one** connected component at 3×, 5× and 10× the
baseline risk (793 profiles, 1.9% of patients, 610 of 1,860 lattice deaths). A1-E2 needs at
least two modes, so A1 is negative on development data and is not taken to confirmation.
Structural reading: death risk over clinical profiles is unimodal.

## Adjacent idea A2 — a prognostic score for death at notification
(written before any confirmation output — Mapper or otherwise — was read)

**Rationale.** A unimodal risk landscape implies a single additive score should capture most
of what a flexible model can. In development data, boosting on the raw notification items
reached AUC 0.89 in-sample against 0.79 for age + sex + comorbidity count, so the items carry
signal; whether it survives temporal validation is the question.

**Method (fixed).**
- Model: logistic regression, main effects only, on age band, sex and the 21 items; fitted on
  development seasons 2015–2021. Points = coefficients divided by the smallest absolute
  coefficient ≥ 0.2 and rounded to integers.
- Comparators: simple model (age band + sex + comorbidity count); boosting on the same inputs.
- Temporal validation on 2022–2026, one run.

**Criteria (confirmation).**
- A2-E1 discrimination: integer score AUC ≥ 0.80, 95% CI lower bound > 0.78, and ≥ 0.78 in each
  of the five confirmation seasons.
- A2-E2 additivity: boosting minus score ≤ 0.02 AUC (the topological claim of unimodality).
- A2-E3 gain: score minus simple model ≥ 0.02 AUC, CI above 0.
- A2-E4 calibration: calibration slope between 0.8 and 1.2.
- A2-E5 information bias: among patients notified within 3 days of symptom onset (form filled
  early, before outcome), score AUC ≥ 0.78.
- Reported either way: share of deaths in the top 5% and top 1% of the score; sensitivity
  counting unknown outcomes as survivors; chikungunya replication; severe dengue as outcome.

**Positive result** = A2-E1, E3, E4 and E5 all met. A2-E2 decides whether the "one additive
score suffices" claim can be made.

## Deviation 3 — bug fix (2026-12-28, before any confirmation result was read)
scikit-learn's default logistic solver stopped after ~13 iterations on the heavily weighted
grouped data, under-fitting every logistic model (simple model AUC 0.751 instead of 0.791 on
development data). All logistic fits now use an exact Newton solver, verified against a
binomial GLM. Phenotype definitions are unchanged; the development evaluation is re-run and
supersedes the numbers recorded above. The first confirmation run was aborted unread.

## Outcomes (2026-12-28)
- **Mapper phenotypes, dengue confirmation:** E1 failed (risk ρ = 0.73 < 0.8; prevalence ρ = 0.96).
  E2 gain +0.012 AUC. Mapper labels carried less risk information than LCA (−0.047) and k-means
  (−0.046). Result: **negative**.
- **A2 risk score, dengue confirmation:** all criteria met (AUC 0.860, CI 0.857–0.864; worst
  season 0.818; early-notified 0.856; gain over simple +0.037; boosting − score +0.009;
  calibration slope 0.95). Result: **positive**. Chikungunya replication also met all criteria.

## Additions recorded before they were run
- A1 applied unchanged to chikungunya as a replication: development found 2 modes, so it goes
  to confirmation once.
- Exploratory (labelled as such in any write-up, no pass/fail): subgroup AUCs of the frozen
  score (region, age group, lab-confirmed), cross-disease transfer of each score, a score for
  severe dengue, and a sensitivity analysis dropping records with ≥ 5 comorbidities ticked
  (suspected data-entry artefact behind the negative weight for peptic acid disease).

## Final outcomes (2026-12-28)
- Mapper phenotypes, chikungunya confirmation: negative (risk ρ = 0.59; gain over simple −0.003;
  labels less informative than LCA by 0.080 and k-means by 0.073).
- A1 risk modes, chikungunya confirmation: **positive**. Two modes, both reproduced
  (elderly: RR 11.7, 9.9–13.8; children under 15: RR 5.9, 3.8–9.0), 98 points apart in the
  share aged 60+. Dengue had one mode at every threshold.
- A2 risk score: positive for dengue and chikungunya (see results/riskscore/).
- Exploratory analyses run as listed above; results in results/riskscore/.

## Robustness analyses for the dengue score (added 2026-12-28, after confirmation; post hoc)
Written before running. The score is frozen; none of these can change it. All are sensitivity
analyses on the 2022–2026 seasons and are to be reported as post hoc.
- **R1 information bias.** AUC of the integer score when (a) deaths are limited to those notified
  ≥ 1 and ≥ 3 days before death; (b) deaths are limited to forms typed into the system before the
  date of death, and all records to forms typed within 7 days of notification; (c) patients
  already admitted on or before the notification date are excluded (first-contact population);
  (d) b and c together. Concern if any AUC falls below 0.78 (the E5 bar).
- **R2 current practice.** Sensitivity, specificity and share flagged of the Ministry of Health
  group-B rule computable at notification (age < 2 or ≥ 65, pregnancy, any comorbidity,
  petechiae or positive tourniquet test), against the score at the same share flagged. For
  context only (not available at notification): final classification as warning signs/severe,
  and score AUC within each final class.
- **R3 clinical usefulness.** Integer cut-off table (share flagged, sensitivity, deaths per
  1,000 flagged, patients flagged per death). Decision curves: net benefit of the model, the
  group-B rule, flag-all and flag-none at thresholds 0.5–10 deaths per 1,000.
- **R4 leave-one-region-out.** Refit the same model on development seasons without one region;
  validate on that region's 2022–2026 seasons. Five regions. Concern if any AUC < 0.78.

### Outcomes of R1–R4 (2026-12-28)
- R1: no AUC below 0.78. Deaths notified ≥ 3 days before death 0.874; forms typed before death
  0.876; not yet admitted at notification 0.817 (0.810–0.826); both restrictions 0.830.
  Finding: 67% of deaths (7,222 of 10,827) were already admitted on or before the notification
  date, and 34% were notified on or after the day of death.
- R2: group-B rule flags 26.9%, sensitivity 77.7%; score at the same share, 82.1%. Final
  classification (recorded later) flags 1.9% with sensitivity 76.4%; score at that share 34.5%.
- R3: model net benefit positive at every threshold from 0.5 to 10 per 1,000; group-B rule
  negative from 5 per 1,000.
- R4: AUC 0.800 (Northeast) to 0.878 (South); observed/expected deaths 0.75 to 1.54.
Tables: `results/robust/`.

## Further post hoc analyses (added 2026-12-28, written before running)
- **F1 cleaned score.** Redevelop on 2015–2021 without records ticking ≥ 5 of 7 comorbidities
  (suspected data-entry artefact). Report its table and validation next to the pre-specified
  score. Proposed as the published version only if AUC and calibration are not worse.
- **F2 exact age.** Same model with a linear spline of age in years (knots 1, 5, 15, 30, 45, 60,
  75, 85) instead of seven bands; difference in validation AUC.
- **F3 missing outcomes.** Describe who lacks an outcome; AUC with inverse-probability weights
  for having a known outcome; AUC counting "death under investigation" (code 4) as death; an
  adverse scenario in which patients without outcome die at twice the predicted rate,
  independently of score.
- **F4 sample size.** Events per parameter and heuristic shrinkage factor.

### Outcomes of F1–F4 (2026-12-28)
- F1: cleaned score AUC 0.860 vs 0.860 (difference −0.0007, CI −0.0014 to 0.0001). Calibration on
  all validation patients is worse (slope 0.79, observed/expected 0.80) because the 0.11% of
  records ticking ≥ 5 comorbidities receive very high predicted risk; without them slope 0.94,
  observed/expected 0.98. By the stated rule the cleaned score does not replace the pre-specified
  one unless such records are screened out at input.
- F2: age spline +0.003 AUC (CI 0.0027–0.0038). Bands kept.
- F3: 16.8% without outcome, concentrated in inconclusive/unclassified cases (97% missing) and
  not related to score band (83% known in every band). AUC with inverse-probability weights
  0.860; with 692 deaths under investigation counted as deaths 0.859; adverse scenario (4,359
  extra deaths unrelated to score) 0.757.
- F4: 2,766 deaths, 28 parameters, 99 events per parameter; heuristic shrinkage 0.996.

## Descriptive additions (2026-12-28, post hoc): Table 1 by cohort; score AUC by recorded race/colour.
