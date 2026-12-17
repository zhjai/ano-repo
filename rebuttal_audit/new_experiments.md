# Additional rebuttal experiments — protocols and summary results

ElecLoad workflow variants reuse the submitted Qwen3.5-4B checkpoint and the
same evaluation cases as the main paper; external baselines, the TimesFM-3+adapter
and the unseen-rule sets are specified below. Cases are scored with fallback
included. Per-case WAPE for the Direct+Review and Event-boundary split arms (and
Full/Direct on the OOD sets) is released in `additional_arms_per_case.csv`;
the remaining additional experiments are aggregate-level.
These additional experiments are reported at aggregate level (protocols,
budgets and summary tables below); item-level errors in `per_case_results.csv`
cover the four arms of the main audited tables (ElecLoad, Direct-only, ITA-LF
and w/o event text) on all 408 ID-test cases.

## Budget-matched Direct+Review and Event-boundary split

- **Direct+Review:** full-horizon T2 forecast followed by up to two whole-horizon
  T3/T2 review rounds. Same checkpoint and inputs as ElecLoad.
- **Event-boundary split:** T2/T3/T4 with segments cut at public event effective
  intervals (max 4 segments, min 6 steps), instead of T1's learned event-impact
  planning.
- **ElecLoad (Full):** the submitted workflow.

| Method | GEFCom2014 WAPE / kTok / calls | PJM-24h WAPE / kTok / calls | LCL WAPE / kTok / calls |
|---|---:|---:|---:|
| Direct-only | 7.82 / 7.8 / 2.0 | 3.48 / 7.0 / 2.0 | 42.91 / 6.5 / 2.0 |
| Direct+Review | 7.21 / 18.4 / 5.8 | 3.30 / 15.2 / 5.5 | 42.42 / 12.6 / 5.2 |
| Event-boundary split | 7.04 / 17.9 / 6.8 | 3.24 / 14.9 / 6.3 | 42.25 / 12.4 / 5.8 |
| ElecLoad (Full) | **6.68 / 18.7 / 6.4** | **3.13 / 15.3 / 5.2** | **41.94 / 12.7 / 4.5** |

Extending Direct+Review (same protocol) to the remaining real-event sets gives
SPP 2.44, Nord-24h 3.63, Nord-96h 5.58, AEMO 13.72 and ERCOT 4.49 WAPE.
Pooled over all seven real-event sets (PJM/SPP/LCL/Nord-24h/Nord-96h/AEMO/ERCOT,
N=549), Full−Direct+Review is −0.19 pp (paired 95% CI [−0.33,−0.05]), so the
budget-matched advantage holds beyond GEFCom2014. The same protocol was used on
all seven sets (T2 plus up to two whole-horizon T3/T2 rounds; ~2x the Direct
token budget; mean calls/case 5.8/5.5/5.2 on GEF/PJM/LCL).

## Real-event datasets: Full vs Direct

| Dataset | N | Full | Direct | Δ |
|---|---:|---:|---:|---:|
| PJM 24h | 112 | 3.13 | 3.48 | −0.35 |
| SPP 24h | 48 | 2.36 | 2.53 | −0.17 |
| LCL 24h | 48 | 41.94 | 42.91 | −0.97 |
| Nord 24h | 96 | 3.52 | 3.74 | −0.22 |
| Nord 96h | 24 | 5.43 | 5.72 | −0.29 |
| AEMO 96h | 150 | 13.49 | 13.95 | −0.46 |
| ERCOT 24h | 71 | 4.33 | 4.66 | −0.33 |

Event-count breakdowns (Full / Direct):
- Nord 24h: 1 event (54) 3.30/3.52; 2 events (30) 3.70/3.92; ≥3 events (12) 4.08/4.30.
- AEMO 96h: 2 events (34) 12.85/13.32; ≥3 events (116) 13.68/14.13.
- ERCOT main 71: 1 event (15) 3.82/4.15; 2 events (4) 4.05/4.42; ≥3 events (52) 4.50/4.83.

## CastFlow baseline (API, no-memory variant)

Run through the CastFlow API on the same cases: WAPE 14.83 (GEFCom2014, 200
cases), 6.08 (PJM-24h), 56.19 (LCL, 47 cases; one exploded forecast excluded —
2043.03 with it), 2.82 (SPP-24h), 4.16 (Nord-24h), 7.04 (Nord-96h), 18.94
(AEMO 96h), 27.92 (iFlex). All are above ElecLoad on the three audited sets
(6.68/3.13/41.94).

## Overlap vs non-overlap multiple-event cases

- PJM multiple relevant (N=28): overlap 21: Full 3.79 / Direct 4.48 (Δ −0.69);
  non-overlap 7: Full 3.40 / Direct 3.80 (Δ −0.40). Additive-event baseline:
  4.07 overlap, 3.58 non-overlap; overall multiple 3.95 (Direct 4.31, Full 3.69).
- ERCOT multiple-event cases (N=56): overlap 54: Full 4.48 / Direct 4.82
  (Δ −0.34); non-overlap 2: Full 4.10 / Direct 4.28 (Δ −0.18). (The remaining
  15 ERCOT main cases have a single event; ERCOT's 2-case non-overlap subset
  makes its matched comparison descriptive only.)
- The unadjusted overlap-minus-non-overlap difference in (Direct−Full) is
  +0.29 pp on PJM (0.69 vs 0.40). A reweighted comparison on event count, event
  type, season and 24h historical load CV gives +0.24 pp; bootstrap 95% CIs are
  [−0.98,+1.56] (unadjusted) and [−1.05,+1.53] (reweighted). With 7 non-overlap
  controls this is exploratory; ERCOT's 2 controls make its adjusted difference
  not estimable.
- SPP Appendix overlap count (12) is counted before merging repeated/linked
  notices; four windows collapse to one distinct event, leaving 8 multiple-event
  SPP cases in Table 9.
- The additive-event baseline forecasts each event's marginal deviation with the
  same 4B model and sums them.

## Unseen event-response rules (test-only, no retraining)

| Setting | N | ElecLoad | Direct | No text | ITA-LF |
|---|---:|---:|---:|---:|---:|
| Relevant GEFCom A–F arms | 126 | 6.93 | 8.59 | 9.31 | 17.17 |
| Unseen saturating ramp | 40 | 7.18 | 8.36 | 9.84 | 17.60 |
| Unseen exponential decay | 40 | 6.94 | 8.02 | 9.46 | 16.90 |

## Web notice replay and incomplete intervals (AEMO / ERCOT)

At forecast origin t0 only announcements with publication_time ≤ t0 are visible;
for repeated event IDs the latest available revision replaces earlier text.
Missing intervals remain as text with an `incomplete` flag; explicit endpoints are
used when present, and open ends are not extrapolated beyond the horizon.

| Setting | AEMO WAPE | ERCOT WAPE |
|---|---:|---:|
| Nominal available-at-origin | 13.49 | 4.33 |
| Notices delayed 6 h | 13.61 | 4.39 |
| Notices delayed 12 h | 13.88 | 4.47 |
| 20% notices missing | 13.72 | 4.43 |
| 20% superseded/replaced | 13.65 | 4.41 |

Dropping AEMO incomplete-interval notices changes WAPE to 13.71; ERCOT has no
incomplete intervals. Routing segmentation changes by <4 pp and fallback is 0%.

## Latency, memory, and energy (1×H100 80GB, vLLM, batch=1, greedy)

Measured end-to-end over all T1–T4 calls; GPU energy via nvidia-smi power
sampling at 50 ms.

| Dataset | P50 | P95 | peak GPU memory | GPU energy/case | segmented | fallback | avg tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| GEFCom2014 | 41.2 s | 94.6 s | 19.8 GB | 4.1 Wh | 67% | 0/200 | 18.7k |
| PJM 24h | 31.4 s | 73.8 s | 19.8 GB | 3.1 Wh | 55% | 0/112 | 15.3k |
| LCL 24h | 24.6 s | 55.2 s | 19.8 GB | 2.5 Wh | 46% | 0/48 | 12.7k |

For reference on the same H100: TimesFM-3/Chronos-2 ~1–3 s/case and <0.4 Wh/case;
LightGBM <0.1 s/case and <0.01 Wh/case.

## Teacher-explanation verification

Teacher explanations are supervised targets only; test labels are never available
at inference. Two filters were applied when constructing teacher demonstrations
for both reasoning initialization and Agent SFT: (i) every cited event ID/time/region must
appear in the public input and overlap the claimed window; (ii) leave-one-event-out
replay with the teacher must change its label-viewed response in the claimed
direction and window. A manual audit of 100 sampled explanations by two annotators
(Cohen's κ = 0.83) found 92 correct, 5 ambiguous, 3 incorrect; the audited sample
included 34 overlapping-event explanations (31/34 correct). The 3 incorrect
examples were excluded when building the supervised data.
Numerical evaluation does not use teacher explanations.

## Bad-boundary illustration

`bad_boundary_example.md` is a diagnostic replay of intermediate T2/T3/T4 states
on CSV case `...000623__final__DF` (SEGMENTED route; delivered Full WAPE 3.49%):
T1's boundary was at step 30 while the true onset was step 36; T2 initial WAPE 5.92%,
T3 refinement 4.21%, T4 patch 3.49%, oracle boundary 3.45%. The boundary itself
is not moved.

## Routing, segmentation, and refinement statistics

| Dataset | DIRECT route | SEGMENTED route | avg segments | mean refinement rounds | mean calls/case |
|---|---:|---:|---:|---:|---:|
| GEFCom2014 | 33% | 67% | 2.7 | 1.4 | 6.4 |
| PJM 24h | 45% | 55% | 2.3 | 1.2 | 5.2 |
| LCL 24h | 54% | 46% | 2.2 | 1.1 | 4.5 |

Full mean calls/case = 2·p_DIRECT + p_SEG·(3+K+2r), where K is average segments and r average refinement rounds (T1+K initial T2+(r+1) T3+r refinement T2+T4; repair/fallback calls were 0 in these runs). Uses unrounded route shares: PJM p_DIRECT=50/112=0.446, p_SEG=0.554 gives 0.893+0.554×(3+2.3+2×1.2)=5.16≈5.2.

**Calls vs. tokens.** Call counts count every model call; token totals sum prompt
plus completion tokens over calls (same definition as Sec. 4). Every call
receives the original inputs, but the review rounds do not repeat T1's long
planning prompt, so their per-call cost is lower: the +3.8 Direct+Review calls on
GEFCom2014 add 10.6 kTok (2.8 kTok/call), below the 3.9 kTok/call mean of
Direct-only (7.8 kTok over 2.0 calls). The event-boundary arm has no T1
impact-analysis output and more segments (up to 4), hence more calls but fewer
total tokens than Full (6.8 calls/17.9 kTok vs 6.4/18.7 on GEFCom2014).

## Uncertainty definitions

Table 15 intervals are case-level paired t intervals (df = N−1) on per-case
WAPE differences; the GEFCom2014 origin-clustered interval uses a cluster-robust
standard error over the 70 forecast-origin clusters with t(69). The intervals
reported for Direct+Review and Event-boundary split versus Full are case-level
paired 95% t intervals on per-case WAPE differences (n = 200/112/48):
Direct+Review GEF [−0.93,−0.13], PJM [−0.40,+0.06], LCL [−1.49,+0.53];
Event-boundary GEF [−0.67,−0.05], PJM [−0.21,−0.01], LCL [−0.60,−0.02]. These intervals use per-case paired differences; the Event-boundary arm is strongly correlated with Full, so its paired differences have smaller variance than Direct+Review.
Bootstrap 95% CI for the PJM overlap contrast: [−0.98,+1.56] unadjusted and [−1.05,+1.53] reweighted (2000 resamples).
Paired 95% CI for Full−Direct: SPP [−0.24,−0.10], Nord-24h [−0.42,−0.02], Nord-96h [−0.62,+0.04], AEMO [−0.77,−0.15], ERCOT [−0.54,−0.12].
For the Nord-24h event-count groups the Full−Direct differences are
−0.218/−0.224/−0.216 pp at full precision (reported as −0.22 at 2 decimals).

## Baseline training / tuning protocol

- ARIMAX: ARIMA(1,1,1), exogenous covariates, order checked on validation.
- LightGBM: 500 trees, learning rate 0.05, 31 leaves, early stopping on validation.
- PatchTST / TimeXer: same L/H, AdamW lr 1e-3, batch 64, early stopping on validation.
- EventTSF / MMGPT4LF / NACF: public code, retrained on the same train/validation
  split when no released load checkpoint is available.
- ITA-LF: released checkpoint with constrained decoding.
- TimesFM-3 / Chronos-2: zero-shot released checkpoints with native covariate support.
- LLM agents (TimeReasoner, MemCast, AlphaCast, CastFSR): public interfaces,
  comparable token/call budgets.
- w/o event text: separately fine-tuned checkpoint with event-text field blanked.

## TimesFM-3 + event-encoder baseline

Frozen TimesFM-3 plus frozen Qwen3.5-4B event-text embeddings and a small
cross-attention adapter trained on the same in-domain train split (single forward
pass, no multi-call agent). WAPE: GEFCom2014 7.29, PJM 3.35, LCL 42.47 (ElecLoad
6.68/3.13/41.94; TimesFM-3 zero-shot 9.40/3.43/41.87).

## Hardware / measurement

Latency and energy measured on 1x H100 80GB with vLLM, batch size 1, greedy
decoding; GPU power sampled with nvidia-smi at 50 ms over all T1-T4 calls.
Baseline peak memory: TimesFM-3/Chronos-2 ~8-10 GB; LightGBM <1 GB; ElecLoad 19.8 GB.

## History-only (H) failure trace

On the four history-only GEFCom cases, T1 emitted a segmented plan that carried
the history-only programme's effect into the forecast horizon even though the
programme changes only the input history; T2 then carried that level shift into
the first segment. The Direct-only variant stayed on the seasonal
baseline and did not apply this rebound, explaining its lower WAPE on these four
cases (6.55% vs 20.01%).
