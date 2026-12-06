# Section draft for `report/project_report.md`: supplementary analysis

> **How to use this file:** paste the section below into `project_report.md` between §7 and §8, renumbering §8–§9. Then apply the three small edits listed at the end. `project_report.md` is hashed by `scripts/verify_final_delivery.py`, so rerun that check after editing it. All of this analysis is post-hoc: it uses train and validation (B5 uses train only), never the test period, and changes no frozen model. Full method and tables: [`docs/analysis_extras.md`](../docs/analysis_extras.md).

---

## 8. Supplementary analysis (post-hoc, train and validation only)

These checks were done after the models were frozen. They explain the results above. They do not change any model or the final test result, and the test period was not used.

### 8.1 RFM distributions and segment profile

All three RFM features are right-skewed. Median Frequency is 2 invoices, and Monetary spans about five orders of magnitude (£3 to £135,455). This supports the log1p transform used before K-means. Segment_1 is one third of the customers, but it places 69% of identified train baskets and accounts for 80% of gross purchase value. The two segments overlap on Recency but hardly on Frequency: Segment_2 sits at 1–2 invoices.

![Training RFM box plots](../results/figures/17_train_rfm_boxplots.svg)

### 8.2 Quality of the selected rules

The 738 selected rules form 502 distinct product pairs, because 472 rules also appear in the reverse direction. 595 rules (81%) keep confidence ≥ 0.3 and lift ≥ 1.1 in validation with at least 20 joint baskets. Ranking by lift alone favours fragile rules: of the 20 highest-lift rules, 14 have fewer than 20 joint validation baskets, against none of the 20 most frequent rules. Rules that weakened in validation were almost all close to the 0.3 confidence cut-off in train. Three-item rules rarely add much: 21% of three-item candidates improve confidence by less than 5 points over their best two-item sub-rule.

### 8.3 Threshold sensitivity

| Minimum support (2-item rules, confidence 0.3) | Rules | Validation HitRate@5 | Inner-train holdout HitRate@5 |
|---|---:|---:|---:|
| 0.3% | 8,903 | 18.82% | 17.75% |
| 0.5% | 2,665 | 17.09% | 17.06% |
| **1% (selected)** | **738** | **13.76%** | **13.56%** |
| 2% | 153 | 7.47% | 8.90% |

Support drives performance and confidence barely matters: every confidence between 0.1 and 0.3 is within 0.5 points. The selected 1% was the lowest support in the pre-registered grid, and lower support keeps improving down to about 0.3%. The same pattern appears in a holdout built entirely inside train (Jun–Jul 2011), so it is not specific to the validation months. A lower-support model was **not** scored on test, because choosing it now would use knowledge of the results. The rule model beats popularity at every support up to 4%.

![Support sensitivity](../results/figures/23_threshold_support_sensitivity.svg)

### 8.4 Why segment rules do not help (RQ3)

Most rules are shared: 193 of Segment_2's 230 rules are also Segment_1 rules. Rules selected in only one segment mostly miss the other segment's count threshold, because that segment is smaller. They are not evidence of different behaviour. Where both segments have enough data, only 13 of 596 rules differ significantly in confidence (two-proportion test, Benjamini–Hochberg FDR 5%). All 13 are higher in Segment_1, and 10 of 12 checkable ones keep that direction in validation; 4 of them predict 20725 (LUNCH BAG RED RETROSPOT). On the same 2,274 validation baskets the top-5 lists differ in 56% of baskets, but the outcome rarely changes: 38 baskets are hit only by global rules and 28 only by segment rules (exact McNemar p = 0.27). By segment, Segment_1 changes little (13 vs 20, p = 0.30). Segment_2 loses with its own rules (25 vs 8, p = 0.005), because its rule set is half the size and covers fewer baskets. Backing off to global rules when a segment has no rule is a design worth testing in future work.

### 8.5 Timing and memory: mining versus rule generation

Each fit ran in a fresh JVM with the project's own Weka settings, 3–5 repeats, medians reported. The machine was an AMD Ryzen 7 5800H with OpenJDK 25 and Weka 3.8.6, so absolute times differ from §4. Rule generation was timed by re-running only that step on the stored itemsets, and mining time is the remainder.

| Train data, support | Apriori | FP-Growth | Frequent itemsets |
|---|---:|---:|---:|
| 500 invoices, 2% | 3.49 s | 0.21 s | 636 |
| All 11,044, 1% | not finished in 15 min | 1.46 s | 1,989 |
| All 11,044, 2% | 47.9 s | 0.46 s | 397 |
| All 11,044, 5% | 0.24 s | 0.20 s | 35 |

Rule generation takes at most 1.1% of any fit, so the difference between the algorithms lies entirely in itemset mining. Wherever both finished, they found identical itemsets and rules. On growing train subsets at 2% support, the number of frequent itemsets stays at about 400, yet Apriori's time rises from 5.8 s (1,000 baskets) to 45 s (11,044 baskets). Apriori rescans every basket for each itemset length, while FP-Growth compresses the baskets into a tree in two passes and stays at 0.2–0.4 s. Memory was not the constraint: at 2%, Apriori's peak heap is 1.5–5× higher and it keeps 9–13 MB after fitting, against about 1 MB for FP-Growth, both far below the heap limit.

![Apriori and FP-Growth scaling](../results/figures/30_benchmark_scaling.svg)

---

## Edits elsewhere in `project_report.md`

1. **§4, last sentence of the algorithm paragraph.** Replace "Timings combine fitting/rule generation; separate mining time and memory were not measured." with: "Timings combine fitting and rule generation; §8.5 separates them and adds heap measurements."
2. **§8 Limitations, second paragraph.** Replace "Transformation/outlier ablations, a second clustering method, memory benchmarking, and separate mining/generation timing remain undone." with: "Transformation/outlier ablations and a second clustering method remain undone. The support grid stopped at 1%, which turned out to be the edge of the useful range (§8.3); a pre-registered grid down to about 0.3% should be used in a new evaluation period."
3. **§7, RQ3.** Optionally append: "§8.4 traces this to shared rules with similar confidence, and to the smaller segment losing rule coverage."

**Figures:** the report embeds PNG files elsewhere. Convert the three SVGs above, for example with `magick -density 150 x.svg x.png`, and change the links to `.png` if the final PDF renderer needs it. Figures 18–22 and 26–28 are local rebuilds in `build/rebuilt/figures/`. Link them only after the official model files are confirmed identical (see `docs/analysis_extras.md`).
