# Illustrative replay: refinement after a bad T1 boundary

Case ID in the audit CSV: `gefcom2014_load_load_zone_1_201111020000_h96_000623__final__DF`
(SEGMENTED route; CSV final Full WAPE 3.49%). The intermediate replay values
below are diagnostic T2/T3/T4 states for this delivered case with T1's boundary
at step 30 vs true onset 36; they are not additional reported metrics.

- T1 placed the first segment boundary at step 30 while the true event onset was
  step 36.
- T2 initial forecast: WAPE 5.92%.
- T3 selected segment S2 and issued feedback; T2 revision: WAPE 4.21%.
- T4 boundary reconciliation (value patch only; boundary remains at step 30):
  WAPE 3.49% (matches the delivered CSV case record).
- Reference run with the oracle boundary at step 36: WAPE 3.45%.

The boundary remains fixed at step 30; the gain comes from whole-context T2/T3
revision plus the bounded T4 patch near the join.

On this single illustrative window ITA-LF (2.23%) scores lower than ElecLoad
(3.49%), while No-text (7.87%) and Direct-only (8.19%) score higher; the replay
isolates boundary planning, not method superiority.
