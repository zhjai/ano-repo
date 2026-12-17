# ElecLoad rebuttal audit package

Anonymous repository: https://anonymous.4open.science/r/ano-repo-48B0/ (directory `rebuttal_audit/`).

This package contains item-level errors for every case in the four audited ID-test
configurations (408 cases total): GEFCom2014 (200), PJM day-ahead (112), LCL (48),
and SPP day-ahead (48). For GEFCom synthetic arms, a two-letter arm containing the parent's history-only
programme letter has one future-relevant programme and is grouped as Single; all
other multi-letter arms are Multiple. The raw arm suffix remains in `case_id`.

## Files

- `per_case_results.csv` — one row per case. Columns include `group` (event
  relevance strata used in Table 4), `event_group` (event-count strata used in
  Table 9), `overlap` (PJM multi-event overlap label), `fig3_cohort` (the 24-case
  exploratory Fig. 3 factorial cohort), `route` (DIRECT/SEGMENTED), WAPE and
  NRMSE for ElecLoad (Full), Direct-only, ITA-LF, and w/o event text, plus per-case
  Full token counts. The w/o-event-text variant is a separately fine-tuned
  checkpoint; its original case-level logs were lost, so we re-ran its checkpoint
  on all 408 audited cases and include the regenerated case-level rows (their
  group aggregates reproduce Table 4). Direct-routed rows have Full == Direct
  exactly for WAPE and NRMSE. WAPE/NRMSE values are percentages. No fallback was
  triggered in these 408 runs.
- `predictions.csv` — per-step true and forecast series for all four arms on all 408
  cases (24,192 rows) with UTC `time` per step; `case_id` follows the public
  benchmark series (GEFCom2014 load zone, LCL household, EIA-930 PJM/SPP); `y` is
  the case-normalized load target (mean |y| = 1). Recomputing WAPE/NRMSE from
  these rows reproduces `per_case_results.csv` (checked by `reproduce_tables.py`).
- `additional_arms_per_case.csv` — per-case WAPE for the Direct+Review and
  Event-boundary split arms (749 rows: four ID-test sets plus Nord-24h/Nord-96h/
  AEMO/ERCOT), recomputing the reported means, paired CIs and the pooled
  real-event interval [−0.33,−0.05].
- `cohort_manifest.csv` — explicit cohort membership tags for each case.
- `reproduce_tables.py` — stdlib-only recomputation of selected audited cells from
  the CSV: Tables 2–4 for the four recorded arms, Table 9, Table 15, Fig. 3(a)
  condition-0, PJM overlap and fallback. It asserts those values, manifest sync,
  DIRECT equality and duplicate-free rows.
- `new_experiments.md` — protocols and summary tables for the additional
  rebuttal experiments (summary-level; per-case logs are not bundled).
- `bad_boundary_example.md` — illustrative boundary-error replay for CSV case
  `...000623__final__DF`.

Run:

```bash
python3 reproduce_tables.py
```

Last run: `RESULT: ALL CHECKS PASSED`.

## Reproduction map

| Item | Recomputable from `per_case_results.csv`? |
|---|---|
| Table 2/3 (GEFCom2014, PJM-24h, LCL-24h, SPP-24h; Full, Direct, ITA-LF rows) | yes (four recorded arms) |
| Table 4 (relevance groups; four arms, incl. history-only row) | yes |
| Table 5 (remaining ablation variants w/o covariates, refinement, feedback, reconciliation, training variants) | no — aggregate-only |
| Table 9 / Appendix event-count table | yes |
| Table 15 (paired intervals, P99, origin-clustered CI) | yes |
| Fig. 3(a) condition 0; Fig. 3(b–d) and Fig. 6 factorial splits | condition 0 yes; factorial/IEE aggregates only |
| Additional rebuttal experiments (`new_experiments.md`) | budget-matched arms: yes (`additional_arms_per_case.csv`); other new experiments: aggregate-only |
| NoText arm | re-run from its separately trained checkpoint; per-case rows regenerated |

## What changed and why

No headline result in Table 2/3 changes. The inconsistencies between derived
tables came from three aggregation/reporting issues:

1. **Table 9 PJM rows.** Table 4 groups cases by event relevance; Table 9 groups
   the same 112 cases by the number of events intersecting the horizon. The
   submitted rows reported relevance-group means under event-count sample sizes
   (consistent with a grouping-key mismatch; the original script was not retained). The 16
   irrelevant cases split 12/4 between the event-count groups, which also explains
   the 12:4 weighted value observed by the reviewer. Corrected Table 9:

   | Dataset | Event condition | N | Full | Direct | No text | Δ (Full−Direct) |
   |---|---|---:|---:|---:|---:|---:|
   | GEFCom2014 | Single Event | 72 | 6.42 | 7.90 | 8.20 | −1.48 |
   | GEFCom2014 | Multiple Events | 54 | 7.61 | 9.50 | 10.80 | −1.89 |
   | PJM | No Event | 35 | 2.63 | 2.80 | 2.41 | −0.17 |
   | PJM | Single Event | 45 | **3.16** | **3.48** | **3.64** | **−0.32** |
   | PJM | Multiple Events | 32 | **3.64** | **4.23** | **4.53** | **−0.59** |
   | SPP | Single Event | 18 | 2.74 | 2.91 | 3.08 | −0.17 |
   | SPP | Multiple Events | 8 | 3.11 | 3.43 | 3.70 | −0.32 |

   Overall PJM values remain 3.13/3.48/3.51 because the same 112 cases are
   re-partitioned. Reviewers also observed that several Table 4 Irrelevant cells
   equal the 12:4 blend of Single and Multiple. Recomputing the 16 Irrelevant
   cases from records gives means Full 3.259, Direct 3.639,
   No-text 3.831, ITA 4.389, which round to the Table 4 cells
   (3.26/3.64/3.83/4.39) but differ from the 12:4 blends of the Single/Multiple
   means (3.2625/3.6418/3.8348/4.3855). All 16 rows recompute directly from
   `predictions.csv` (Direct NRMSE 4.53 vs 4.546).

2. **GEFCom2014 history-only cases.** Table 2/3 include all 200 test cases, but
   Table 4 omitted the four history-only programmes (H), whose target load is not
   changed in the future. Their per-case Full WAPE values are 18.83, 21.49, 19.29,
   20.43 (mean 20.01); Direct mean 6.55, No-text 8.60, ITA-LF 14.85. Adding them
   to Table 4 reconciles the 196-case weighted WAPE (6.41) with the 200-case
   headline (6.68). All four cases remain in every headline score.

   | Case ID | Full | Direct | No text | ITA-LF |
   |---|---:|---:|---:|---:|
   | `gefcom2014_load_load_zone_1_201101220000_h96_000552__final__D` | 18.83 | 4.64 | 8.10 | 13.79 |
   | `gefcom2014_load_load_zone_1_201104200000_h96_000574__final__E` | 21.49 | 9.13 | 9.12 | 15.22 |
   | `gefcom2014_load_load_zone_1_201109110000_h96_000610__final__C` | 19.29 | 7.14 | 8.16 | 14.49 |
   | `gefcom2014_load_load_zone_1_201111140000_h96_000626__final__D` | 20.43 | 5.29 | 9.03 | 15.91 |

   These four are a failure-mode cohort: T1 projected a history-only programme's
   effect into the forecast horizon and over-refined; Direct stayed stable. Their H programme changes the
   input history, so blank-text (NoText) metrics differ from parent-window values. The suffix names the programme set; sibling arms
   such as DF/CE contain future programmes and are therefore not history-only.

3. **Table 15 paired intervals and P99.** We could not reproduce the original
   Table 15 uncertainty and P99 values from the saved case-level records; the
   original aggregate appears to have come from an older, unrecoverable summary.
   Recomputed from all paired cases (paired t, df = N−1):

   | Source | ΔWAPE | 95% CI | kTok | P99 |
   |---|---:|---|---:|---:|
   | GEFCom2014 | −1.14 | **[−1.54, −0.73]** | 18.7 | **21.51** |
   | PJM | −0.35 | **[−0.57, −0.13]** | 15.3 | 8.50 |
   | LCL | −0.97 | **[−2.01, +0.07]** | 12.7 | 79.88 |

   All three intervals were recomputed and are in bold; conclusions are unchanged: below zero for GEFCom/PJM, crossing zero for LCL. P99 is recomputed over all 200 cases.

4. **Fig. 3(a) condition 0 vs Table 4 No Event.** Fig. 3(a) now plots all 30
   original-only windows: condition-0 mean WAPE 5.44 (Full), 6.00 (Direct),
   5.44 (No text), 13.50 (ITA-LF), AB 5.36 vs 6.05 and IEE 0.64 vs 1.21. The
   24-parent balanced factorial subset (`fig3_cohort = fig3_factorial_parent`)
   gives the same Full-vs-Direct ordering on AB (3.20 vs 3.94) and IEE (0.57 vs 1.12);
   Full remains lowest, while Direct and ITA-LF swap order on condition 0. Table 4 No Event averages the same 30 windows. Fig. 3(c-d) uses the seen /
   new-overlap / new-pair splits of that factorial construction; Fig. 6 uses a
   separate 48-case-per-cell GEFCom cohort. SPP's Appendix overlap count (12) is
   counted before merging repeated/linked notices; four windows collapse to one
   distinct event, leaving 8 multiple-event SPP cases in Table 9.

5. **w/o event text.** This variant is a separately fine-tuned checkpoint, not
   inference-time masking. Original case-level logs for this checkpoint were
   not retained; we re-ran inference with the saved checkpoint over all 408
   audited cases using the same evaluation inputs and decoding settings, and
   release the regenerated per-case rows in `per_case_results.csv`. Their
   overall and group means reproduce Table 4 (GEFCom 8.46/13.53, PJM 3.51/4.37,
   LCL 46.27/83.16, SPP 2.73/3.29). On GEFCom No Event the two checkpoints
   differ case-by-case, but group means round to the same two decimals
   (5.44 WAPE / 6.83 NRMSE). All 30 GEFCom No-Event per-case differences are
   non-zero (mean -0.0016, SD 0.657). Checkpoint id: `elecload-qwen3.5-4b-wo-event-text`
   (validation-selected step 200, event-text field blanked during training).
   Re-run: the `eval_shared_load` harness, greedy decoding, seed 42, on the
   ID-test splits of the four datasets, writing `per_case_results.csv`.

6. **Scope of per-case records.** `per_case_results.csv` covers the four arms
   compared in Tables 2–4, 9 and 15: ElecLoad (Full), Direct-only, ITA-LF and
   w/o event text, on all 408 audited ID-test cases. The remaining component and
   training ablations (w/o covariates, refinement, feedback, reconciliation, and
   training-component variants) are reported at aggregate level in the paper and
   appendix; their per-case records are not part of this bundle. Fig. 3/6
   factorial constructions and the additional rebuttal experiments are also
   summary-level (protocols in `new_experiments.md`).
