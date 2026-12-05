# Classification task: customer repurchase prediction

This covers Steps 2–4 of the course brief (classification with Weka, 10-fold cross-validation, run time). It is separate from the frozen basket-completion evaluation: it writes new files only and does not touch the final-evaluation lock.

## Task

- **Instances:** identified customers with at least one valid invoice before the cutoff.
- **Target `repurchase`:** `yes` if the customer places at least one valid invoice in the 90 days starting at the cutoff, otherwise `no`.
- **Features** use only invoices strictly before the cutoff, so no label information leaks into them (checked in `tests/test_repurchase_data.py`).

| Snapshot | Cutoff | Label window | Customers | `yes` | Use |
|---|---|---|---:|---:|---|
| train | 2011-08-01 | to 2011-10-29 | 3,145 | 1,626 (51.7%) | 10-fold CV, final model |
| later | 2011-09-10 | to 2011-12-08 | 3,368 | 1,917 (56.9%) | Chronological check (`--test`) |

The train snapshot has the same 3,145 customers and RFM values as the project's RFM table. The later window ends on the last full day of the data.

| Feature set | Attributes |
|---|---|
| `rfm` | recency_days, frequency, monetary_gbp |
| `full` | rfm + tenure_days, invoices_last_90d, avg_basket_value_gbp, avg_basket_products, distinct_products, mean_days_between_invoices (missing for one-invoice customers), is_uk, segment |

`segment` is the project's K=2 K-means segment. For new customers it is assigned by the K-means rule: the nearest train centroid in train-standardized log RFM space. On train customers this reproduces the K-means labels exactly (100%). The labels currently come from the B1 local rebuild, and switch to `results/tables/models/cluster_assignments_train.csv` automatically when that file exists.

## Methods

Each method is configured in `src/WekaClassifierRunner.java` and its model file is named after it:

| Method | Weka class | Settings |
|---|---|---|
| `BASELINE` | ZeroR | Always predicts the training majority class |
| `DECISIONTREE` | J48 (C4.5) | Weka defaults |
| `NAIVEBAYES` | NaiveBayes | Supervised discretization, because the features are strongly skewed |
| `RANDOMFOREST` | RandomForest | 100 trees, seed 42, one thread so times compare fairly |

## Running

```bash
.venv/bin/python scripts/run_classifiers.py              # ARFF files + all methods, both feature sets (~15 s)
.venv/bin/python scripts/run_classifiers.py --data-only  # ARFF files only
```

The runner can also be called directly. Paths can be absolute or relative, and ARFF or CSV:

```bash
java --add-opens java.base/java.lang=ALL-UNNAMED -cp build/java:/path/to/weka.jar WekaClassifierRunner \
     --method DECISIONTREE --train data/classification/repurchase_full_train.arff \
     --test data/classification/repurchase_full_later.arff --out results/classification/full
```

Options are `--folds` (default 10), `--seed` (42), `--class` (default: last attribute), `--positive` (default: last class value) and `--label`.

**Outputs in `--out`:**
- `<METHOD>.model`, a Weka binary that Weka itself can reload (`-l`).
- `<METHOD>_<label>_report.txt`, with Weka's summary, per-class details and confusion matrix. For J48 it also contains the tree.
- `metrics.csv`.
- Test predictions.

The script also writes `results/tables/classification/classification_metrics.csv` and `data_summary.json`.

**Cross-validation** follows Weka's `Evaluation.crossValidateModel` step by step: randomize with the seed, stratify, then `trainCV`/`testCV`. The folds are run explicitly so that model building and prediction can be timed separately. The results equal Weka's own `-x 10 -s 42` command line exactly: 2,187 / 2,183 / 2,083 correct for J48 / NaiveBayes / RandomForest on `rfm`.

## First results (10-fold CV on the train snapshot)

| Features | Method | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | AUC | Build ms / fold | Predict ms / fold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| — | Baseline | 51.7% | 0.517 | 1.000 | 0.682 | 0.50 | — | — |
| rfm | Decision tree | 69.5% | 0.711 | 0.693 | 0.702 | 0.740 | 31 | 0.6 |
| rfm | Naive Bayes | 69.4% | 0.721 | 0.667 | 0.693 | 0.756 | 24 | 0.8 |
| rfm | Random forest | 66.2% | 0.674 | 0.671 | 0.673 | 0.719 | 360 | 12.7 |
| full | Decision tree | 68.6% | 0.706 | 0.673 | 0.689 | 0.731 | 45 | 0.6 |
| full | Naive Bayes | 68.9% | 0.744 | 0.608 | 0.669 | 0.757 | 32 | 1.2 |
| full | Random forest | 67.4% | 0.689 | 0.673 | 0.681 | 0.734 | 577 | 11.6 |

On the later snapshot, trained on the full train snapshot, the best is Random forest on `full`: accuracy 69.5%, AUC 0.773, against a 56.9% baseline. The other models score 65.3–67.8% accuracy (AUC 0.69–0.75).

**Reading these numbers:**
- All models beat the baseline by about 17 points of accuracy.
- With three RFM features, the simple models do best. Random forest overfits them a little.
- The extra features help Random forest but not J48 or Naive Bayes in CV. They are the starting point for the Step 3 improvement experiments.
- Times are from one JVM per method on this laptop. The first folds include JVM warm-up, so treat small differences in milliseconds as noise.

## Step 3: improvement experiments

**Script:** `scripts/run_improvement.py` (about 10 minutes; finished configurations are reused) · **Design and statistics:** `src/classifier_improvement.py` · **Tests:** `tests/test_classifier_improvement.py` · **Cluster-then-classify:** `src/SegmentedClassifier.java`

```bash
.venv/bin/python scripts/run_improvement.py
.venv/bin/python scripts/run_improvement.py --report-only   # tables and figure from existing runs
```

**Outputs:**
- `results/tables/classification/improvement_{summary,comparisons,later,folds}.csv` and `improvement_selection.json`
- `results/figures/31_classification_improvement.svg`
- One model per configuration in `results/classification/improvement/`

### Design (fixed in code before the runs)

- **22 configurations:**
  - Each method on RFM alone.
  - RFM plus one feature group: activity (tenure, invoices in the last 90 days, mean gap between invoices), basket (average basket value, average products per basket, distinct products), country, or the K-means segment.
  - All features.
  - **Cluster-then-classify:** one model per K-means segment on RFM, through `SEGMENTED_<METHOD>`. This is the brief's "improve by clustering".
  - The majority baseline.
- **Evaluation:** 10 × 10-fold stratified CV on the train snapshot. Every configuration gets the same 100 folds (seeds 42–51), so the comparisons are paired.
- **Statistics:**
  - Primary metric: AUC of `yes`. Accuracy and F1 are tested too.
  - Comparisons use the corrected resampled t-test (Nadeau & Bengio, 2003), the test Weka's Experimenter uses. Plain t-tests on repeated CV are far too optimistic because the training sets overlap.
  - p-values are Holm-adjusted within each family: feature groups, clustering, and algorithms.
- **Selection rule:** the highest mean CV AUC wins. The later snapshot is reported for every configuration but used for nothing.
- **Note on AUC values:** the AUCs here are means of per-fold AUCs. They are a little lower than the pooled AUC that Weka prints for one CV run, e.g. 0.724 vs 0.740 for the decision tree on RFM.

### Results (mean over 100 folds)

| Model | Accuracy | Precision | Recall | F1 | AUC [corrected 95% CI] | Build ms | Predict ms |
|---|---:|---:|---:|---:|---|---:|---:|
| Baseline | 51.7% | 0.517 | 1.000 | 0.682 | 0.500 | 2 | 0.2 |
| **Decision tree · rfm (Step 2)** | 69.2% | 0.708 | 0.690 | 0.698 | 0.724 [0.701, 0.748] | 9 | 0.3 |
| Naive Bayes · rfm | 69.3% | 0.721 | 0.663 | 0.690 | 0.757 [0.739, 0.774] | 7 | 0.4 |
| **Naive Bayes · full (selected)** | 69.0% | 0.745 | 0.610 | 0.670 | 0.758 [0.741, 0.776] | 8 | 0.5 |
| Random forest · rfm | 65.7% | 0.673 | 0.658 | 0.665 | 0.718 [0.699, 0.738] | 313 | 14.9 |
| Random forest · full | 67.2% | 0.686 | 0.673 | 0.679 | 0.732 [0.714, 0.749] | 538 | 12.3 |

All 22 rows are in `improvement_summary.csv` and Figure 31.

### Findings

**1. The algorithm is the improvement; the extra features and the clusters are not.**
- **Naive Bayes vs decision tree:**
  - On RFM: +0.032 AUC (Holm p = 0.001).
  - On all features: +0.026 AUC (Holm p = 0.001).
  - Accuracy is the same, about 69%.
- **Random forest:** about the same AUC as the decision tree, but 3.5 points lower accuracy on RFM (Holm p = 0.002). It is also about 40 times slower to build and predict.
  - With only three features, its random feature choice at each split has little to choose from, and its fully grown trees overfit.

**2. No feature group gives a significant gain** after the Holm adjustment, for any method.
- The largest effects are the basket features:
  - decision tree +0.015 AUC (raw p = 0.08)
  - random forest +0.012 AUC (raw p = 0.05)
- All features for random forest: +0.014 AUC (raw p = 0.04, Holm 0.61).
- Naive Bayes changes by at most 0.003 with any group.

**3. Clustering does not improve the classifiers.**
- **Segment as a feature:** changes AUC by at most 0.0014 for every method.
- **One model per segment:**
  - decision tree +0.019 AUC (raw p = 0.035, Holm p = 0.10, not significant)
  - Naive Bayes −0.006
  - random forest 0.000
- **Why:** the K=2 segment is a coarse summary of the same three RFM values the classifiers already see, so it adds no new information. Splitting the data also halves the training set for each model.
- This is the same pattern as the rule experiments (B4): segment rules did not beat global rules either.

**4. The selected model trades recall for precision.**
- The pre-stated rule selects **Naive Bayes on all features**: AUC 0.758 against 0.724 for the Step 2 tree.
  - Difference +0.034, corrected 95% CI [+0.016, +0.053], p = 0.0004.
- Accuracy is unchanged (−0.2 points, p = 0.82).
- F1 at the default 0.5 threshold is lower (−0.028, p = 0.001): it finds fewer of the returning customers (recall 0.61 vs 0.69), but more of its "yes" predictions are right (precision 0.745 vs 0.708).
- So its gain is in **ranking** customers by likelihood to return, which is what AUC measures. That is the useful property for targeting a campaign at the top-scored customers. For a fixed yes/no decision, the threshold would need to be lowered.
- Naive Bayes on RFM alone is statistically indistinguishable: AUC 0.757, and its F1 is no worse than the tree's (p = 0.55). It is the simpler choice if fewer inputs are preferred.

**5. The later snapshot agrees.**
- Trained on the whole train snapshot and scored once on customers at 2011-09-10:
  - selected model: AUC 0.747, accuracy 66.5%
  - Step 2 tree: AUC 0.692, accuracy 67.8%
  - baseline: accuracy 56.9%
- Random forest with basket features scores highest there (AUC 0.796), but it ranked only 12th in CV. Choosing it now would mean selecting on the check set, so it is reported as a lead for future work, not as the result.

**6. Run time.**
- Naive Bayes and the decision tree build in under 20 ms and predict 315 customers in under 1 ms.
- Random forest takes 300–540 ms to build and 11–15 ms to predict, single-threaded on this laptop.
- For this data size, the fast models are also the best models.
