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
