# Task brief: packaging, final report and slides

**Branch:** `thinh-branch` · **Course brief:** `docs/Project Assignment.2026.pdf` · **Report template:** `docs/Data Mining Project Report template.pdf`

This brief hands over the second half of the project. The analysis and code are done, tested and documented. What's left is turning them into the submission:
- a packaging script and the `code/` folder
- the final `report.pdf`
- the slides
- the contributions table
- optionally, a small Heart Disease run

## 1. What's already done

| Part of the brief | Where it is | Write-up |
|---|---|---|
| Step 1: cleaning and data analysis | `src/preprocessing.py`, audit and preparation scripts | `docs/raw_audit_report.md`, `docs/data_preparation_report.md`, `docs/eda_report.md` |
| Step 2: classification with Weka (predict whether a customer buys again within 90 days) | `src/WekaClassifierRunner.java`, `scripts/run_classifiers.py` | `docs/classification.md` |
| Step 3: improvement (clustering, features, algorithms) | `src/SegmentedClassifier.java`, `scripts/run_improvement.py` | `docs/classification.md`, section "Step 3" |
| Step 4: 10-fold CV, run time | Same as above | Same as above |
| Sequence mining (Weka GSP) | `src/WekaSequenceMiner.java`, `scripts/run_sequence_mining.py` | `docs/sequence_mining.md` |
| Single program with absolute or relative paths and models named after the method | `src/DataMiningFramework.java`, `scripts/build_framework.py` | `docs/command_line.md` |
| Association rules, K-means, extra analyses | Existing pipeline, `scripts/analysis_*.py` | `docs/experiment_report.md`, `docs/analysis_extras.md` |
| Pre-presentation report (results filled in) | `report/Pre_Presentation_Report.docx` | — |

**Headline results:**
- **Classifier:**
  - Naive Bayes on all features: AUC 0.758, accuracy 69.0%, against a 51.7% baseline.
  - The Step 2 decision tree: AUC 0.724.
  - Clustering and extra features did not improve the classifier; the algorithm did.
- **Sequences:** repeat buying is the strongest pattern. Sequential rules predict first purchases of new products about 3.3 times better than the base rate.

## 2. Setup (about 15 minutes)

1. **Java 17 or newer**, and **Weka 3.8.6 or 3.8.7** (`weka.jar`).
2. **Weka's GSP package**, which is not in `weka.jar`:
   ```
   java -cp <path>/weka.jar weka.core.WekaPackageManager -install-package generalizedSequentialPatterns
   ```
   It installs into `~/wekafiles/packages/`, which is `%USERPROFILE%\wekafiles\packages\` on Windows.
3. **Python 3.12+** with `pandas numpy reportlab pytest` in a virtual environment.
4. **Environment variables:**
   - Set `WEKA_JAR` to your `weka.jar`. The scripts default to `~/weka-3-8-6/weka.jar`.
   - On Windows, also make sure `java` and `javac` are on PATH, or set `JAVA_EXE` and `JAVAC_EXE`.
5. **Check the setup:**
   ```
   python -m pytest -q                      # 78 tests should pass
   python scripts/build_framework.py        # -> build/framework/framework.jar
   java -jar build/framework/framework.jar --help
   ```

**`results/` is not in git.** You need it for the report figures and tables, so regenerate it:

| Command | Time | Gives |
|---|---|---|
| `python scripts/run_classifiers.py` | 15 s | Step 2 results, models |
| `python scripts/run_improvement.py` | 10 min | Step 3/4 tables, Figure 31 |
| `python scripts/run_sequence_mining.py` | 15 s | Sequence tables, Figure 32 |
| `python scripts/analysis_weka_inputs.py`, then the B1–B5 commands in `docs/analysis_extras.md` (Summary section) | ~30 min (B5 alone is ~25) | Figures 17–30 |

Each command should reproduce the numbers in the docs exactly. If one doesn't, stop and say so; don't adjust anything to make it match.

**Converting figures:** the figures are SVG. Convert them for the report with, for example, `magick -density 150 x.svg x.png`, or open them in a browser and export.

## 3. Tasks

### Task 1: Packaging script (your main coding contribution)

Write `scripts/package_submission.py` so that one command builds the exact structure the brief requires, plus the zip:

```
<memberIDs_Names>/
├── report.pdf
└── code/
    ├── framework.jar          (python scripts/build_framework.py --dist <...>/code)
    ├── lib/weka.jar, lib/generalizedSequentialPatterns.jar
    ├── data/                  classification/*.arff, sequences/*.arff  (+ heart_disease/ if Task 4 is done)
    ├── src/                   Java sources and the Python data-preparation scripts (program files)
    └── README.txt             how to run, written for the grader
```

**Requirements:**
- Take the folder name and the path to `report.pdf` as arguments.
- Never include `.venv`, `build/`, `__pycache__`, `results/` or lock files.
- Print the final file list and zip size.
- On the raw dataset: decide with your teammate whether to include `Online Retail.xlsx` (23 MB) in `code/data/raw/` or give its UCI link and SHA-256 in the README. The cleaning steps need it.

**README.txt** should cover, briefly:
- requirements (Java 17+)
- the three commands from `docs/command_line.md`, using the included data
- what each output file is
- that paths can be absolute or relative

**Done when:**
1. You unzip the result into a new folder on a different machine (or a fresh folder).
2. From a *different* directory, you run every README command once with relative paths and once with absolute paths.
3. Every command works, and `classify` prints the same numbers as `docs/classification.md`, e.g. DECISIONTREE cv10 accuracy 0.6954 on `repurchase_rfm_train.arff`.
4. Note what you tested in the README.

### Task 2: Final report → `report.pdf`

Start from `report/Pre_Presentation_Report.docx`. It already follows the template and has every result.

1. **Remove the pre-presentation framing:**
   - the "Status of this report" paragraph
   - the Status boxes
   - the "Before the final report" list
2. **Fill in the remaining yellow placeholders:**
   - team members and IDs
   - the final run command in the appendix, using `framework.jar`
3. **Add an "Assumptions" paragraph to §1:**
   - The dataset is not on the suggested list, and the instructor could not be reached in time.
   - Apriori/FP-Growth association rules and GSP together form the "sequence mining" part.
4. **Add the contributions table** (Task 5).
5. **Check against the template:**
   - It has the required introduction, body, conclusions and references.
   - **Every number matches the docs in section 1 of this brief.** Don't round differently or re-derive anything.
6. **References:** three were added from general knowledge rather than the project notes. Verify each against a real source before submitting:
   - Witten et al. 2016
   - Srikant & Agrawal 1996
   - Nadeau & Bengio 2003
7. **Export to PDF** and check the tables and figures in the PDF itself.

### Task 3: Slides

About 10–12 slides covering:
1. Problem and dataset
2. Cleaning
3. Label and features
4. Classifiers and results
5. Improvement experiments, honestly: algorithm helped; clustering and features did not
6. Sequence mining
7. Run time
8. Conclusions and limitations

Use Figures 31 and 32 and Tables 3, 5 and 7 of the report. Rehearse one live command, e.g. `java -jar framework.jar classify --train ... --test ...`, in case the grader asks for a demo.

### Task 4 (optional, recommended): Heart Disease table

This hedges the risk that a strict grader expects one of the suggested datasets. It is also a self-contained coding task.

1. Download the Kaggle dataset `oktayrdeki/heart-disease`.
2. Write `scripts/prepare_heart_disease.py`:
   - Document the missing-value handling and categorical encoding.
   - Put the target column (heart-disease status; check its exact name in the file) last.
   - Write ARFF to `data/heart_disease/`.
   - Use a fixed train/test split, or train only with 10-fold CV.
3. Run `java -jar framework.jar classify --train data/heart_disease/... --out results/heart_disease`.
4. Add a short subsection to §5 of the report with one table (accuracy, F1, AUC, build and predict time per method) and two or three sentences.

**Done when:** the script runs from a clean checkout, the table is in the report, and the README mentions the data.

### Task 5: Contributions table (both of you)

The group-collaboration score is 20 points, so the table should be specific. List who did what by area: preprocessing, classifier, improvement experiments, sequence mining, command-line program, packaging, Heart Disease, report sections, slides. Point to file names or commits where possible.

## 4. Rules

- **Don't edit the frozen files:**
  - `configs/`, `results/models/`, `results/tables/models/`, `results/tables/final_test/`
  - `src/model_metrics.py`, `src/final_evaluation.py`, `scripts/evaluate_final_test.py`, `report/project_report.md`
  - These belong to the original locked evaluation. New work goes in new files.
- **Don't re-tune anything after seeing results.** The improvement design and selection rule were fixed before running, and the report says so. A model that looks better on the later check, such as Random forest with basket features at AUC 0.796, is reported as future work, not swapped in.
- **Git:** work on your own branch and open a pull request into `thinh-branch`. Don't commit `results/`, `build/`, `.venv`, or LibreOffice `.~lock.*#` files.
- **Questions:** check `docs/classification.md`, `docs/sequence_mining.md` and `docs/command_line.md` first. They explain each method and every number.

## 5. Suggested order

1. Setup, and regenerate `results/` (day 1).
2. Task 1, the packaging script. Test it early with a placeholder `report.pdf`.
3. Task 4, Heart Disease, if you're doing it, so its table can go into the report.
4. Task 2, the report, and Task 5, contributions.
5. Task 3, the slides.
6. A final package build with the real `report.pdf`, then a fresh-folder test before uploading to Blackboard.
