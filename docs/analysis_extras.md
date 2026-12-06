# Supplementary analysis (Part B)

These analyses add to the frozen results without changing them. Scripts write new files only. They never edit `results/tables/models/`, `results/tables/final_test/` or any file listed in the final-evaluation lock. Nothing here was used to select models.

## Summary

| Part | Question | Answer | Figures | Status |
|---|---|---|---|---|
| B1 | What do the RFM features and the two segments look like? | Heavily skewed features. One third of customers (Segment_1) place 69% of baskets and 80% of gross value | 17–19 | 17 final; 18–19 local rebuild |
| B2 | Are the 738 selected rules sound? | 81% hold in validation. Ranking by lift alone picks fragile rules. 738 rules are 502 product pairs | 20–22 | Local rebuild |
| B3 | How sensitive is the model to its thresholds? | Support matters and confidence barely does. The chosen 1% is at the grid edge: 0.3% scores about 5 points higher on two later periods | 23–25 | Final |
| B4 | How do segment rules differ from global rules? | Mostly shared, with similar confidence (13 of 596 differ). Splitting hurts the smaller Segment_2 (p = 0.005) | 26–28 | Local rebuild |
| B5 | Where does the time go, and why do Apriori and FP-Growth differ? | Over 98.9% is itemset mining. Same output; Apriori's time grows with the number of baskets. Memory is not the limit | 29–30 | Final (this machine) |

**Status meanings:**
- *Final*: the inputs are in the repository and the outputs are in `results/`.
- *Local rebuild*: the official model files are not in the repository yet. The outputs are in `build/rebuilt/`. Each rebuild reproduces every documented count, and each section ends with the steps to follow when the official files arrive.

**Run order from a fresh checkout** (needs `data/processed/`, Java and `weka.jar`):

```bash
.venv/bin/python scripts/analysis_weka_inputs.py
.venv/bin/python scripts/analysis_rebuild_clusters.py
.venv/bin/python scripts/analysis_rfm_clusters.py --assignments build/rebuilt/cluster_assignments_train.csv
.venv/bin/python scripts/analysis_rebuild_rules.py
.venv/bin/python scripts/analysis_rule_review.py --rules build/rebuilt/selected_global_rules.csv
.venv/bin/python scripts/analysis_threshold_sensitivity.py
.venv/bin/python scripts/analysis_rebuild_segment_rules.py
.venv/bin/python scripts/analysis_segment_rules.py --rebuilt
.venv/bin/python scripts/analysis_benchmark.py      # about 25 minutes
.venv/bin/python -m pytest -q
```

**Known gap:** the analysis figures are SVG only. `scripts/verify_final_delivery.py` requires every figure in `results/figures/` to exist as both PNG and SVG. Before that check runs on a merged `results/`, convert them, for example with `magick -density 150 x.svg x.png`.

A section for the project report is drafted in [`report/supplementary_analysis.md`](../report/supplementary_analysis.md).

## B1. RFM box plots and cluster overview

**Script:** `scripts/analysis_rfm_clusters.py` · **Logic:** `src/rfm_analysis.py` · **Tests:** `tests/test_rfm_analysis.py`

```bash
.venv/bin/python scripts/analysis_rfm_clusters.py
```

RFM is recomputed from `data/processed/baskets.csv` with the same `make_rfm` function used in preparation. The cutoff is 2011-08-01, and only fully identified train invoices are used. This gives the same 3,145 customers as Figure 6.

Box plots use the log1p scale because all three features are strongly right-skewed. Quartiles and whiskers (Tukey, 1.5 × IQR) are computed on that scale. Axis labels show original units.

### All train customers (`results/figures/17_train_rfm_boxplots.svg`)

| Feature | Q1 | Median | Q3 | Whisker range | Max | Beyond whiskers |
|---|---:|---:|---:|---|---:|---:|
| Recency (days) | 25 | 62 | 127 | 3–243 | 243 | 37 customers |
| Frequency (invoices) | 1 | 2 | 3 | 1–10 | 114 | 135 customers |
| Monetary (GBP, gross) | 251 | 521 | 1,211 | 24–12,034 | 135,455 | 40 customers |

Source table: `results/tables/analysis/rfm_boxplot_stats.csv`.

- Half of the customers bought only once or twice before the cutoff. The 135 customers with 11 or more invoices are flagged by the whiskers but kept, as the outlier policy requires.
- Monetary spans about five orders of magnitude, which is why clustering uses log-z features.
- Recency has few extreme values, because it is bounded by the 243-day training window.

### By segment (`18_cluster_rfm_boxplots.svg`, `19_cluster_overview.svg`, `cluster_overview.csv`)

**Status: local rebuild, Weka 3.8.6.** The official `results/tables/models/cluster_assignments_train.csv` is not in the repository yet. Until it arrives, the labels below come from rerunning the project's own K-means settings locally (K=2, seed 42, 20 starts). That run writes only to `build/rebuilt/`, which is git-ignored, so it cannot collide with the official files or with anything teammates read.

```bash
.venv/bin/python scripts/analysis_weka_inputs.py          # inputs -> build/weka_inputs/
.venv/bin/python scripts/analysis_rebuild_clusters.py     # labels -> build/rebuilt/
.venv/bin/python scripts/analysis_rfm_clusters.py --assignments build/rebuilt/cluster_assignments_train.csv
```

Weka numbers clusters arbitrarily, so the rebuild names them by the report's convention: Segment_1 has the higher median Monetary. The rebuild matches the experiment report on every documented value: sizes, all three medians, and train basket counts.

| Segment | Customers | Median R / F / M | Train baskets | Share of customers | Share of baskets | Share of gross value |
|---|---:|---|---:|---:|---:|---:|
| Segment_1 | 1,048 | 19 days / 5 / £1,640 | 6,955 | 33.3% | 69.0% | 79.9% |
| Segment_2 | 2,097 | 102 days / 1 / £315 | 3,120 | 66.7% | 31.0% | 20.1% |

- One third of the customers (Segment_1) place about two thirds of the identified train baskets and about 80% of gross purchase value.
- The segments overlap on Recency but barely overlap on Frequency: Segment_2's whole box sits at 1–2 invoices.
- Segment_2 spans £3–£3,979 and 1–6 invoices. Every customer above £3,979 (170 customers) is in Segment_1.

**When the official file arrives:**
1. Run `.venv/bin/python scripts/analysis_rebuild_clusters.py --compare`. It diffs the labels customer by customer.
2. If they are identical, run `scripts/analysis_rfm_clusters.py` with no flag. That writes the final figures to `results/` without the "local rebuild" stamp.
3. If they differ, use the official file only and update this section.

## B2. Rule review: redundancy, rare high-lift, and later-period weakness

**Scripts:** `scripts/analysis_rebuild_rules.py`, `scripts/analysis_rule_review.py` · **Logic:** `src/rule_review.py`, `src/weka_local.py` · **Tests:** `tests/test_rule_review.py`

This addresses the TODO item "Review rare high-lift, redundant, and impractical rules; do not select only the first lift-ranked rows." The review uses train and validation only, never test, and removes nothing from the model.

**Status: local rebuild, Weka 3.8.6.** The official `selected_global_rules.csv` is not in the repository yet. The rebuild reruns the original FP-Growth call at 1% support and applies the documented selection: 2 items, confidence ≥ 0.3, lift ≥ 1.1, joint count ≥ 20. Every rule count is re-verified independently in Python. It reproduces the report exactly: 3,242 candidate rules, **738 selected**, and the same counts, confidence, lift and validation values for the five rules listed in `docs/experiment_report.md`.

```bash
.venv/bin/python scripts/analysis_weka_inputs.py      # once
.venv/bin/python scripts/analysis_rebuild_rules.py    # -> build/rebuilt/selected_global_rules.csv
.venv/bin/python scripts/analysis_rule_review.py --rules build/rebuilt/selected_global_rules.csv
```

Outputs go to `build/rebuilt/figures/20–22_*.svg` and `build/rebuilt/tables/analysis/rule_review_*.csv`.

### Review checks (stated in advance in `src/rule_review.py`)

| Check | Rules | What it means |
|---|---:|---|
| Selected rules | 738 | |
| Distinct product pairs | 502 | A→B and B→A are one pair |
| Reverse also selected | 472 (236 pairs) | The same co-purchase counted twice |
| Same 5-digit code family | 30 | Colour/size variants, e.g. 85099C → 85099B |
| Code neighbours, within 5 (heuristic) | 308 | Probably the same product range |
| High lift, top fifth (≥ 22.0) | 148 | |
| **Rare high-lift** | **44** | High lift but < 20 joint baskets in validation |
| Thin validation evidence | 84 | < 20 joint baskets in validation (any lift) |
| Weakened in validation | 59 | Enough data, but validation confidence < 0.3 or lift < 1.1 |
| **Holds in validation** | **595 (81%)** | Neither thin nor weakened |

### Findings

1. **Ranking by lift alone picks fragile rules.** Of the top 20 rules by lift, 14 have thin validation evidence and only 6 hold. Of the top 20 by joint count, none are thin and 18 hold. The top-20 lift list also covers only 10 product pairs, because each appears in both directions. In the highest-lift fifth, 30% of rules have thin validation evidence, against 2–12% in the other fifths (Figure 22).
2. **Most rare high-lift rules are one product range.** 30 of the 44 come from six consecutive codes, 22916–22921. Every pair among them is selected in both directions (lift 50–55, 147–171 joint train baskets), but each pair occurs in only 10–16 validation baskets. This looks like a set that was bought together and then largely stopped selling. Product names need the train catalog, which is not yet in the repository.
3. **Weakening happens mostly near the threshold.** The 59 weakened rules have median lift 6.6, against 9.1 overall, and 97% of them had train confidence below 0.45, just above the 0.3 cut-off (Figure 21). No rule with train confidence above 0.5 weakened.
4. **There is substantial redundancy, but it is not harmful for recommendation.** Both directions of a pair serve different baskets, so they stay in the model. For reporting, count 502 pairs, not 738 independent findings.
5. **Choosing 2-item rules is supported.** Of 687 three-item candidates at 1% support, 142 (21%) improve confidence by less than 5 points over their best 2-item sub-rule, and 18 do not improve it at all.
6. **The consequents are concentrated.** 85099B is the consequent of 50 rules, 85123A of 25 and 20725 of 22. Recommendations will often converge on a few best-sellers.

For presentation, `rule_review_shortlist.csv` lists the 15 strongest rules. It keeps only rules that hold in validation, one direction per pair, ranked by joint count.

**When the official files arrive:**
1. Run `.venv/bin/python scripts/analysis_rebuild_rules.py --compare`.
2. If they are identical, run `scripts/analysis_rule_review.py` with no flag. Outputs then go to `results/` with product names filled in.
3. If they differ, use the official files and update this section.

## B3. Threshold sensitivity of the global rules

**Script:** `scripts/analysis_threshold_sensitivity.py` · **Logic:** `src/threshold_sensitivity.py` · **Tests:** `tests/test_threshold_sensitivity.py`

This addresses the TODO item "Save … threshold-sensitivity figures". It is post-hoc: the frozen model (1% support, 2 items, confidence 0.3) is unchanged, and test is never read.

```bash
.venv/bin/python scripts/analysis_weka_inputs.py               # once
.venv/bin/python scripts/analysis_threshold_sensitivity.py     # about 1 minute
```

**Outputs:**
- Figures: `results/figures/23_threshold_support_sensitivity.svg`, `24_threshold_confidence_sensitivity.svg` and `25_threshold_inner_check.svg`.
- Tables: `results/tables/analysis/threshold_protocol_grid.csv`, `threshold_sensitivity_sweeps.csv` and `threshold_sensitivity_summary.csv`.
- Weka pools go to `build/weka_runs/` and are not committed.

**Method:**
- One FP-Growth pool is mined at 0.3% support and capped at 3 items.
  - Unbounded mining at 0.3% runs out of 4 GB of memory.
  - At 0.5%, the capped and unbounded pools are identical (37,820 rules).
- A rule at any higher support is exactly a pool rule whose joint count is at least ceil(support × N). This gives every rule set without mining again.
- Every count is re-verified in Python.
- 0.3% is the lowest support used. At 0.2% the pool has 2.15M rules, and its count floor (23) is almost the protocol's absolute minimum of 20.

**Check before anything else:** the script first rebuilds the 18-configuration protocol grid and stops unless it matches the experiment report. It matches on all of these:
- 3,242 / 218 / 0 rules at 1% / 2% / 5%
- selected configuration 1%, 2 items, confidence 0.3
- 738 rules
- 405 / 2,944 = 13.76%
- popularity baseline 82 / 2,944

### Findings

| Minimum support (2-item rules, confidence 0.3) | Rules | Validation HitRate@5 | Coverage | Inner holdout HitRate@5 |
|---|---:|---:|---:|---:|
| 0.3% (below the grid) | 8,903 | 18.82% | 95.6% | 17.75% |
| 0.5% (below the grid) | 2,665 | 17.09% | 93.2% | 17.06% |
| **1% (selected)** | **738** | **13.76%** | **84.3%** | **13.56%** |
| 2% | 153 | 7.47% | 60.9% | 8.90% |
| 5% | 0 | 2.79% (popularity only) | 0% | — |

**1. Support is the threshold that matters, and the selected 1% is at the edge of the grid** (Figure 23).
- HitRate@5 rises steadily as support falls and only levels off around 0.3–0.35%.
- The 1% grid value was the lowest one tried, so the protocol could not see this.

**2. The trend is not specific to the validation months** (Figure 25).
- The same procedure was repeated inside train only, mining on Dec 2010–May 2011 and scoring on Jun–Jul 2011 (2,743 baskets).
- It gives almost the same curve: 13.56% at 1% and 17.75% at 0.3%.
- So the gain from lower support is a stable property of this data, not an artefact of the months used for selection.

**3. Confidence matters much less near the chosen value** (Figure 24).
- At 1% support, lowering confidence from 0.3 to 0.1 adds only 10 hits (13.76% → 14.10%). Every value from 0.1 to 0.3 is within 0.5 points of the best.
- Above 0.3, coverage and HitRate fall together, to 9.27% at 0.5 and 4.55% at 0.7.
- 0.3 is a sound choice.

**4. 3-item rules do not earn their size.**
- From 0.5% to 2% support, 3-item rules score within half a point of 2-item rules, sometimes slightly above, while using 1.1–5× as many rules.
- At the selected 1% they score lower (13.32% vs 13.76%).
- At 0.3% they need 124,742 rules against 8,903 and score lower on both periods.
- This agrees with the 2-item choice and with B2 finding 5.

**5. Lower support has costs.**
- There are about 12× more rules at 0.3%, each with as few as 34 supporting train baskets.
- B2 showed that rules with thin evidence are the ones most likely to weaken later.

### What this does and does not mean

- **It does not change the frozen model or the final test result.** Scoring a lower-support model on test now would be choosing after seeing the data, so this analysis deliberately does not do it.
- **It is a limitation and a future-work item for the report:** "the protocol's support grid stopped at 1%, which turned out to be the edge of the useful range. A pre-registered grid down to about 0.3% would probably have found a stronger model, with about 5 points more HitRate@5 on two separate later periods."
- **The rule model's lead over popularity holds at every support up to 4%.** The 1% choice was conservative, not wrong.

## B4. Global versus segment rules: shared rules, group-specific rules, and real differences

**Scripts:** `scripts/analysis_rebuild_segment_rules.py`, `scripts/analysis_segment_rules.py` · **Logic:** `src/segment_rule_comparison.py` · **Tests:** `tests/test_segment_rule_comparison.py`

This addresses the TODO item "Compare common/group-specific rules and confidence/lift differences with sufficient evidence".
- It uses train and validation only and changes no model.
- The experiment report already shows that segment rules do not beat global rules (14.07% vs 14.51%). B4 explains why, rule by rule and basket by basket.

**Status: local rebuild, Weka 3.8.6.** The official segment rule files are not in the repository yet.
- The rebuild follows `scripts/segment_experiments.py` step by step, using the local K=2 labels from B1.
- It reproduces §5 of the experiment report exactly:
  - 10,075 / 6,955 / 3,120 train baskets
  - 455 / 574 / 230 rules
  - minimum counts 101 / 70 / 32
  - 64 / 330 / 320 hits out of 2,274

```bash
.venv/bin/python scripts/analysis_weka_inputs.py               # once
.venv/bin/python scripts/analysis_rebuild_clusters.py          # once (B1)
.venv/bin/python scripts/analysis_rebuild_segment_rules.py     # -> build/rebuilt/segment_rules/
.venv/bin/python scripts/analysis_segment_rules.py --rebuilt   # -> build/rebuilt/figures/26-28, tables/analysis/segment_*.csv
```

**Rules stated before looking at the results** (in `src/segment_rule_comparison.py`):
- A rule's confidence is compared between segments only if its antecedent appears in at least 30 train baskets of **each** segment.
- The test is a two-proportion z test. Results are corrected for testing 596 rules (Benjamini–Hochberg, FDR 5%).
- A significant difference is then checked for the same direction in validation, if each segment has at least 10 validation baskets with the antecedent.

### Findings

**1. Most rules are shared** (Figure 26). 612 distinct rules appear across the three groups:

| Selected in | Rules |
|---|---:|
| Global + Segment_1 + Segment_2 | 193 |
| Global + Segment_1 | 253 |
| Segment_1 only | 128 |
| Segment_2 only | 29 |
| Global + Segment_2 | 8 |
| Global only | 1 |

Of Segment_2's 230 rules, 193 are also Segment_1 rules. Segment_2 has few rules of its own.

**2. "Group-specific" rules are mostly threshold effects, not different behaviour.**
- 381 rules are selected in Segment_1 but not in Segment_2:
  - 248 fail in Segment_2 only on the joint count, which is expected with 3,120 baskets against 6,955.
  - 120 fail on both joint count and confidence.
  - 13 fail on confidence only.
- Of the 365 that can be tested, only **12** have a significantly different confidence.
- The 37 rules selected only in Segment_2 fail in Segment_1 on count or confidence, but **none** differs significantly.

**3. Where both segments have enough data, they agree closely** (Figure 27).
- Of 596 testable rules, **13** (2%) differ significantly in confidence. All 13 are higher in Segment_1.
- 10 of the 12 that can be checked keep that direction in validation.
- The median difference is +0.04, with Segment_1 higher in 395 of 596 rules.
- The real differences are concentrated:
  - 4 of the 13 point to 20725 (LUNCH BAG RED RETROSPOT) and 4 to 20727.
  - Example: 21931 → 20725 has 36% confidence in Segment_1 against 13% in Segment_2, and 42% vs 22% in validation.
  - Frequent buyers combine these lunch bags with other products much more often.

**4. Lift differs between segments mostly because base rates differ, so compare confidence instead.**
- Log lift is highly correlated across segments (r = 0.93).
- Even so, the median Segment_1 lift is only 0.76 times Segment_2's, although Segment_1 confidence is usually higher.
- Lift divides by how common the consequent is within the group, and the consequents are more common in Segment_1 baskets: median 1.59 times as often, and more often for 84% of the rules.
- Basket sizes are similar (19.7 vs 18.4 distinct products), so this is not a basket-size effect.

**5. Basket by basket, segment rules change the list but rarely the outcome** (Figure 28).
- On the same 2,274 validation baskets, the top-5 lists differ in 56% of baskets.
- The hidden product is hit by:
  - both methods in 292 baskets
  - neither in 1,916
  - only global rules in 38
  - only segment rules in 28
- The difference is not significant (exact McNemar p = 0.27).

**6. The effect depends on the segment, and it cancels out in the total.**

| Validation baskets | Only global hits | Only segment hits | McNemar p | Rule coverage, global → segment |
|---|---:|---:|---:|---|
| Segment_1 (1,570) | 13 | 20 | 0.30 | 79.3% → 80.3% |
| Segment_2 (704) | 25 | 8 | 0.005 | 72.0% → 68.9% |

Segment_2 is the smaller, less active group, and it loses from having its own rules. Its rule set has half as many rules (230 vs 455), so fewer baskets get any rule-based recommendation, and global rules win 25 to 8. Segment_1 may gain a little, but not significantly. This is a post-hoc subgroup result on validation, but the Segment_2 effect stays below 0.05 even after a Bonferroni correction for the three tests (0.014).

### What this means for the report

- RQ2's answer ("segments do not improve recommendations") has a clear cause:
  - The two segments mostly buy the same pairs with similar confidence.
  - Splitting the data mainly removes evidence from the smaller segment.
- A better design would back off to global rules when a segment has no rule, or would mine segment rules only for the larger segment. That is future work and was not tested here.
- **When the official files arrive:**
  1. Run `.venv/bin/python scripts/analysis_rebuild_segment_rules.py --compare`.
  2. If they are identical, run `scripts/analysis_segment_rules.py` without `--rebuilt`. That writes to `results/`.

## B5. Timing and memory: itemset mining versus rule generation

**Scripts:** `scripts/analysis_benchmark.py`, `src/WekaTimingBench.java` · **Logic:** `src/benchmark_analysis.py` · **Tests:** `tests/test_benchmark_analysis.py`

This addresses three TODO items:
- "Time itemset mining separately from rule generation and document memory methods if measured."
- "Explain identical Apriori/FP rules with different runtimes."
- "memory benchmarking" in the report's list of undone work.

It uses train data only. The numbers are specific to this machine: AMD Ryzen 7 5800H, 16 logical CPUs, 15 GB RAM, OpenJDK 25.0.5, Weka 3.8.6. They show how the two algorithms compare here, not universal speeds. The project's original timings were taken on a different machine with Weka 3.8.7.

```bash
.venv/bin/python scripts/analysis_weka_inputs.py     # once
.venv/bin/python scripts/analysis_benchmark.py       # about 25 min (full-train Apriori at 1% runs to its 15-min limit)
.venv/bin/python scripts/analysis_benchmark.py --quick          # a few minutes: matched subset, small sizes
.venv/bin/python scripts/analysis_benchmark.py --report-only    # redraw from build/benchmark/runs.csv
```

**Outputs:**
- Figures: `results/figures/29_benchmark_mining_vs_generation.svg` and `30_benchmark_scaling.svg`.
- Tables: `results/tables/analysis/benchmark_{runs,summary,agreement,ratios}.csv` and `benchmark_environment.json`.

### Method

- **Same fits as the project.**
  - `WekaTimingBench` configures Apriori and FP-Growth exactly as `WekaExperimentBridge.mine`.
  - It builds the input table with the bridge's own `binaryData`.
  - Each fit runs in a fresh JVM, as in `run_weka_fits.py`.
  - Repeats alternate which algorithm goes first.
- **Splitting the time.**
  - Weka's `buildAssociations` is timed as a whole, which is what the project reported.
  - Then only the rule-generation step is run again on the itemsets Weka just stored. For FP-Growth this is its public `generateRulesBruteForce`; for Apriori it is its `findRulesQuickly` step.
  - Mining time = total − generation.
  - A run is rejected unless the regenerated rule count equals Weka's.
- **Memory, measured as JVM heap with `-XX:+UseSerialGC` and `-Xmx4g`.**
  - *Peak heap* is the sum of heap-pool peaks during the fit. The peaks are reset after a full GC just before the fit. It includes garbage not yet collected, so it depends on the garbage collector and the heap size.
  - *Held by model* is the heap still used after a full GC with the fitted model kept alive, minus the same figure before the fit.
  - Neither figure includes JVM code or metaspace.
- **Datasets.**
  - The project's matched 500-invoice subset, at 2% and 5% support.
  - All 11,044 train invoices, at 1%, 2% and 5%.
  - Nested random subsets of 500–11,044 invoices at 2% support, to show scaling.
  - Medians of 3–5 repeats.
- **Timeouts.** Apriori on full train got 15 minutes instead of the protocol's 45 seconds, to see whether it finishes at all. A timeout skips the remaining repeats, as in the protocol.

### Findings

| Data, support | Algorithm | Median total | of which rule generation | Peak heap | Held by model | Itemsets / rules |
|---|---|---:|---:|---:|---:|---|
| 500 invoices, 2% | Apriori | 3.49 s | 7 ms | 108 MB | 12.5 MB | 636 / 1,112 |
| 500 invoices, 2% | FP-Growth | 0.21 s | 2 ms | 33 MB | 1.0 MB | 636 / 1,112 |
| Full train, 1% | Apriori | **not finished in 15 min** | — | — | — | — |
| Full train, 1% | FP-Growth | 1.46 s | 4 ms | 168 MB | 1.7 MB | 1,989 / 4,270 |
| Full train, 2% | Apriori | 47.9 s | 4 ms | 135 MB | 10.2 MB | 397 / 218 |
| Full train, 2% | FP-Growth | 0.46 s | 1 ms | 88 MB | 0.8 MB | 397 / 218 |
| Full train, 5% | Apriori | 0.24 s | 2 ms | 33 MB | 1.1 MB | 35 / 0 |
| Full train, 5% | FP-Growth | 0.20 s | 0.1 ms | 36 MB | 0.8 MB | 35 / 0 |

Rule counts here include rules of every length. The project's 3,242 / 218 / 0 count only rules with up to 3 items.

**1. Almost all the time is itemset mining.**
- Rule generation never takes more than 1.1% of a fit, and at most 7 ms.
- So the difference between the algorithms is entirely in how they find frequent itemsets.

**2. The results are identical; only the search differs.**
- Wherever both algorithms finished (5 settings plus 6 subset sizes), they found exactly the same number of frequent itemsets and rules in every repeat.
- B2/B3 already checked the rule contents and counts in Python.

**3. FP-Growth is much faster where there is real work to do.**
- 16× faster on the 500-invoice subset at 2%, and 104× on full train at 2%.
- At 5% there are only 35–47 frequent itemsets, and both take about 0.2 s, which is mostly JVM start-up and warm-up.
- At 1% on full train, Apriori did not finish in 15 minutes and used about 1 GB of resident memory. FP-Growth finished in 1.5 s.

**4. Why the runtimes differ although the output is the same** (Figure 30).
- Across the subset sizes, the number of frequent itemsets barely changes (393–695), yet Apriori's time grows with the number of baskets: 5.8 s at 1,000, 18 s at 4,000, 45 s at 11,044.
- Apriori makes one pass over every basket for each itemset length, checking each candidate itemset against each basket, so its cost grows roughly with baskets × candidates.
- FP-Growth reads the baskets twice to build a compressed prefix tree, then mines the tree. Its time stays between 0.23 and 0.44 s.
- So the gap widens with data size, not with the size of the result.

**5. Memory.**
- At 2% support, Apriori keeps 9–13 MB of candidate tables after the fit; FP-Growth keeps about 1 MB.
- At 2%, Apriori's peak heap is also 1.5–5× higher. At 5%, with only 35–47 itemsets, both are equal (about 30 MB).
- FP-Growth's peak grows with the data (33 → 88 MB from 500 to 11,044 baskets at 2%), because the tree holds all baskets while mining.
- Both are small next to the 2–4 GB heap. Memory was not the limiting factor; Apriori's time was.

### For the report

- The original timings (Apriori 3,841 ms vs FP-Growth 71.5 ms on the matched subset) and these (3,491 vs 213 ms) differ in absolute terms, but the conclusion is the same.
- FP-Growth's higher figure here comes from fixed start-up cost, because every fit runs in a fresh JVM: about 0.16 s even when there are only 47 itemsets.
- The report can now replace "separate mining/generation timing and memory were not measured" with the method and table above.
