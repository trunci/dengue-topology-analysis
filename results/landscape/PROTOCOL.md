# Protocol — topology of the death-risk landscape across diseases

Written 2026-12-28, before any outcome analysis of the new diseases. (Seen so far for the new
diseases: column lists, item completeness, and the marginal outcome counts of one year, 2019.)
Dengue and chikungunya were analysed earlier under `results/phenotypes/PROTOCOL.md`; they are
re-run here under this common rule and both versions are reported.

## Question
Is the shape of the death-risk landscape over clinical profiles (a) reproducible, (b) clinically
informative, and (c) a valid one-sided check on whether an additive score can be enough?

## Known theory, stated up front
On a full hypercube of binary items an additive log-odds model has connected superlevel sets
(Poelwijk 2011, fitness landscapes). So extra modes are evidence of interaction; one mode is
NOT evidence of additivity. A multi-level factor (age band) can give several modes with no
interaction (U-shaped age risk). The null is therefore the additive model's own surface on the
same observed lattice, not "one mode".

## Cohorts (development → confirmation seasons)
| Cohort | Source | Cases | Dev | Conf |
|---|---|---|---|---|
| dengue | SINAN | probable | 2015–2021 | 2022–2026 |
| chikungunya | SINAN | probable | 2017–2021 | 2022–2026 |
| leptospirosis | SINAN | confirmed | 2007–2018 | 2019–2026 |
| visceral leishmaniasis | SINAN | confirmed | 2007–2018 | 2019–2026 |
| meningitis (all causes) | SINAN | confirmed | 2007–2018 | 2019–2026 |
| spotted fever | SINAN | confirmed | 2007–2018 | 2019–2026 |
| COVID-19, hospitalised | SIVEP-Gripe | CLASSI_FIN 5 | 2020–2021 | 2022–2026 |
| influenza, hospitalised | SIVEP-Gripe | CLASSI_FIN 1 | 2019–2023 | 2024–2026 |
| other respiratory virus, hospitalised | SIVEP-Gripe | CLASSI_FIN 2 | 2019–2023 | 2024–2026 |
Hantavirus was downloaded but dropped before analysis: about 16 deaths a year.

Profile = binary items on the form + 7 age bands. New cohorts: item = 1 if ticked "yes",
else 0; records with no item answered yes/no are excluded. Outcome: death from the disease vs
cure/discharge; other outcomes excluded. Items listed in `arbotopo/landscape.py`.

## Method (frozen on development seasons)
1. Flexible risk surface: gradient boosting on items + age band. Additive surface: main-effects
   logistic regression on the same inputs.
2. Lattice: observed profiles with at least MIN_N patients (20 if n ≥ 1M, 10 if ≥ 100k, else 3);
   neighbours differ by one item or one adjacent age band.
3. High-risk set at level q: the highest-risk profiles holding a share q of lattice patients,
   q ∈ {2%, 5%, 10%}; primary q = 5%. (Replaces the earlier "5× baseline" rule, which cannot be
   used when baseline lethality is above 20%.)
4. Mode = connected component of the high-risk set holding ≥ 5% of that set's patients and ≥ 30
   patients. K_flex, K_add = number of modes of each surface.
5. Stability: K_flex at q = 5% over 20 Poisson resamples of the development data.

## Pre-set criteria (confirmation seasons)
- **L1 reproducibility:** each mode has odds of death ≥ 3× the cohort's (CI lower > 2).
  Met for a cohort if all its modes pass. Overall: ≥ 80% of all modes pass.
- **L2 distinctness:** in cohorts with ≥ 2 modes, every pair differs by ≥ 30 points in some item
  or in the share aged 60+ or under 15.
- **L3 interaction check (one-sided):** call a cohort "flagged" if K_flex > K_add at q = 5% and in
  ≥ 60% of resamples. Prediction: flagged cohorts have boosting − additive AUC > 0.01 with CI
  above 0. Unflagged cohorts carry no prediction; their gaps are reported.
- **L4 additive score:** additive model AUC and calibration slope per cohort (descriptive; the
  0.80 bar from the dengue protocol is reported, not required).
All nine cohorts are reported whatever the result. Confirmation data are read once.

## Outcomes (2026-12-28; confirmation data read once per cohort)
- **L1 met:** 10 of 10 modes reproduced (odds ratios 3.1 to 8.2; weakest: under-5s with other
  respiratory viruses, 3.06, CI 2.42–3.87).
- **L2 met:** both two-mode cohorts (leptospirosis, other respiratory viruses) had distinct modes.
- **L3 not met:** one cohort was flagged (other respiratory viruses, K_flex 2 vs K_add 1, 65% of
  resamples). Predicted gap > 0.01; observed +0.0006 (CI −0.0014 to +0.0025). The interaction
  check is not supported.
- **L4:** additive AUC 0.726 (COVID-19) to 0.905 (spotted fever); boosting minus additive ranged
  −0.009 to +0.011 across nine cohorts.
- Spotted fever: lattice held only 18% of patients; no modes could be defined.
- Chikungunya: under the common rule the paediatric mode appears at q = 2% only, not at the
  primary 5%. The earlier "5× baseline" analysis found and confirmed it.
Table: `results/landscape/summary.csv`.
