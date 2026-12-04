# Supplementary analysis (Part B)

These analyses add to the frozen results without changing them. Scripts write new files only. They never edit `results/tables/models/`, `results/tables/final_test/` or any file listed in the final-evaluation lock. Nothing here was used to select models.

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
