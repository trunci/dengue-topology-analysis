# Signal search protocol (written before any search run — 2026-12-28)

**Context.** The primary test (take-off within 12 weeks, cut-off week 8, all seasons) was null
for dengue and chikungunya. That test has been seen on every season and is not re-used.

**Question.** Is there any forecasting target for which topological features add
out-of-sample skill beyond case-volume, spatial, mobility and history features?

**Split.** Forward-chaining throughout (model for season t trained on seasons < t).
- Development test seasons: 2017–2022. All exploration happens here.
- Confirmation test seasons: 2023–2026. Run **once**, only for hypotheses that pass development.

**Pass criterion (development).** Mean per-season improvement > 0, paired bootstrap 95% CI
(1,000 resamples of units within season) excluding 0, Holm-adjusted across all hypotheses
below, **and** improvement in at least 5 of 6 development seasons.

**Confirmation criterion.** Same sign, 95% CI excluding 0 on 2023–2026.

**Hypotheses (11 tests, dengue; fixed in advance).** Baseline = volume set, comparison =
volume + topology, persistence threshold τ = 0.3 unchanged.
- S1a–d  Take-off (12-week horizon) at cut-off weeks 4, 6, 10, 12.            metric: AUC
- S2a–b  Take-off at week 8 with horizons of 4 and 8 weeks.                    metric: AUC
- S3     Rolling origin: cut-offs 4–12 pooled in one model, week as a feature. metric: AUC
- S4a    Next season epidemic (≥300/100k over the year) from last season's
         persistent-homology topology.                                         metric: AUC
- S4b    Same target, from last season's legacy DMT labels (the preprint's method). AUC
- S5     Region level (510 immediate regions): incidence in weeks 9–20 from
         week-8 regional topology summaries; baseline includes simple dispersion. metric: R²
- S6     Take-off at week 8 in the southern expansion zone (PR, SC, RS) only.  metric: AUC

No other targets, thresholds, feature sets or subgroups will be tried without being added
here first, and every test run is reported, pass or fail.

## Deviation 1 (2026-12-28, recorded before the confirmation run)

- Only five development test seasons exist (2018–2022); 2017 lacks three training seasons.
  The "5 of 6 seasons" rule therefore could not be met as written.
- Development outcome: 0 of 11 tests passed. S5 (region level) met the CI and Holm criteria
  and improved in 4 of 5 seasons.
- With the author's approval, S5 alone is run once on the confirmation seasons 2023–2026.
  It is reported as a protocol deviation. No other test is run on those seasons.
