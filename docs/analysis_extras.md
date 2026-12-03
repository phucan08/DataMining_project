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
