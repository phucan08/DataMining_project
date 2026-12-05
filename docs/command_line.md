# Command-line program

The whole framework runs from one Java program, `framework.jar`. It needs only Java 17 or newer; Python is needed only to rebuild the datasets.

## Build

```bash
.venv/bin/python scripts/build_framework.py                 # -> build/framework/framework.jar + lib/
.venv/bin/python scripts/build_framework.py --dist <dir>    # e.g. the submission's code/ folder
```

The build compiles `src/DataMiningFramework.java`, `WekaClassifierRunner.java`, `SegmentedClassifier.java` and `WekaSequenceMiner.java` into `framework.jar`. It then copies `weka.jar` and Weka's `generalizedSequentialPatterns.jar` into `lib/`, next to it.

The jar's manifest finds the libraries there and opens `java.lang` for Weka, so no `-cp` or `--add-opens` flags are needed. **Keep `lib/` next to `framework.jar`.**

## Use

```bash
java -jar framework.jar --help

# Classification: 10-fold CV on --train, one model per method saved as <out>/<METHOD>.model, evaluated on --test
java -jar framework.jar classify --train data/classification/repurchase_full_train.arff \
                                 --test  /absolute/path/repurchase_full_later.arff --out output

# Apply a saved model to any file with the same columns
java -jar framework.jar predict --model output/NAIVEBAYES.model --test data/classification/repurchase_full_later.arff \
                                --out output/predictions.csv

# Sequential pattern mining (GSP)
java -jar framework.jar sequences --input data/sequences/customer_sequences_train.arff --min-support 0.02 --out output
```

| Command | Options |
|---|---|
| `classify` | `--train` (required), `--test`, `--method all` or a list such as `DECISIONTREE,NAIVEBAYES`, `--out` (default `output`), `--folds 10`, `--repeats 1`, `--seed 42`, `--keep attr1,attr2` (use only these features) |
| `predict` | `--model` and `--test` (required), `--out` (default `predictions.csv`) |
| `sequences` | `--input` (required), `--min-support 0.02`, `--out` (default `output`) |

**Methods:** `DECISIONTREE` (J48), `NAIVEBAYES`, `RANDOMFOREST`, `BASELINE` (majority class), and `SEGMENTED_<method>` (one model per K-means segment; needs a nominal `segment` attribute). `all` runs the first four.

**Files and paths:**
- Paths can be absolute or relative to the current directory, and the files can be anywhere.
- Input can be ARFF or CSV, and the class must be the last attribute.
- CSV works, but ARFF is safer. With CSV, Weka infers the nominal values from each file separately, so a test file whose values first appear in a different order is refused as "does not match".

**Outputs of `classify`** in `--out`:
- `<METHOD>.model`: a Weka binary model with the training header. It also loads in Weka's Explorer and with `weka.classifiers.<class> -l`.
- `<METHOD>_<run>_report.txt`: Weka's evaluation text, plus the tree for J48.
- `<METHOD>_<run>_folds.csv`: per-fold results.
- `<METHOD>_<run>_test_predictions.csv`.
- `metrics.csv`: one row per method and phase, appended across runs.

The program prints a summary table of accuracy, precision, recall, F1, AUC, build time and prediction time.

**Exit codes:** 0 success; 2 bad arguments or files (with a message); 3 missing library; 1 other errors.

## Tested

Run from an unrelated directory, mixing relative paths (including `../..` paths) and absolute paths:
- **`classify`:** the results equal the project scripts and Weka's own `-x 10 -s 42` cross-validation, for example J48 on RFM: 2,187 correct, accuracy 0.6954.
- **`predict`:** matches the test results of `classify`. Plain Weka reloads the saved model and gives the same result.
- **`sequences`:** reproduces the 1,326 patterns.
- **CSV input** gives the same results as ARFF.
- **Wrong columns, missing files and unknown commands** stop with a clear message.
