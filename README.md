# Mining E-commerce Purchasing Behavior Using Association Rules and Customer Segmentation

This Data Mining project analyzes which products are bought together and whether customer segments improve basket completion. **Weka 3.8.7 is required.** The Java bridge runs Apriori, FP-Growth, and SimpleKMeans. Python prepares the data and verifies the results.

## Data and results

The source is UCI Online Retail. After cleaning, 522,537 purchase lines form 19,773 baskets. The project splits whole invoices chronologically into training, validation, and final test sets. Training data supply 3,145 RFM customer profiles and the product catalog. Monetary represents merchandise purchases before returns.

The selected models use 738 global rules and two RFM clusters. Final test uses the frozen models.

| Final-test comparison | HitRate@5 |
|---|---:|
| Global rules vs. product popularity, 5,183 baskets | 8.84% vs. 1.74% |
| Segment rules vs. global rules, same 3,579 baskets | 8.86% vs. 8.80% |

The confidence interval for the segment comparison includes zero. See the [project report](report/project_report.md) and [final evaluation](docs/final_evaluation_report.md).

## Requirements

| Tool | Purpose |
|---|---|
| Windows PowerShell | Runs the project scripts |
| Python 3.12 | Data preparation, metrics, tests, and SVG charts. Install from [requirements-experiments-python.lock.txt](requirements-experiments-python.lock.txt). |
| JDK with `java` and `javac`, plus Weka 3.8.7 | Builds the Java bridge and runs the models. Tested with JDK 25.0.4. |
| Node.js with Sharp | Renders SVG figures to PNG when running the full scripts |

On a fresh Windows environment with Python 3.12 installed, run these commands from the project root. With an existing compatible environment, set `CODEX_PRIMARY_RUNTIME_PYTHON` to its Python executable.

```powershell
py -3.12 -m venv .venv-model
$env:CODEX_PRIMARY_RUNTIME_PYTHON = (Resolve-Path '.\.venv-model\Scripts\python.exe').Path
& $env:CODEX_PRIMARY_RUNTIME_PYTHON -m pip install -r .\requirements-experiments-python.lock.txt
```

For model training and PNG rendering, set the executable and module paths if they differ from the script defaults. The Java and Weka paths below are examples. With Node.js and npm installed, Sharp can be installed in a project-local directory as shown.

```powershell
$env:JAVA_EXE = 'D:\java 25\bin\java.exe'
$env:WEKA_JAR = 'D:\Weka-3-8-7\weka.jar'
npm install --prefix .\build\charts sharp
$env:CODEX_PRIMARY_RUNTIME_NODE = (Get-Command node -CommandType Application).Source
$env:CODEX_PRIMARY_RUNTIME_NODE_MODULES = (Resolve-Path '.\build\charts\node_modules').Path
```

## Verify the saved result

Run from the project root. Set `CODEX_PRIMARY_RUNTIME_PYTHON` as above, then run:

```powershell
& $env:CODEX_PRIMARY_RUNTIME_PYTHON -B .\scripts\evaluate_final_test.py
```

Expected action: `verified_saved_results_without_rescoring`. The evaluator checks the frozen inputs and saved results against their hashes. To also verify report links and refresh the final PNG from its existing SVG, run `& .\scripts\run_final_evaluation.ps1` with Node.js and Sharp configured.

## Reproduce training and validation

Use a separate workspace with the project sources and configuration and its own generated outputs. The current workspace has a final-evaluation lock that blocks the training runner.

```powershell
& .\scripts\run_raw_audit.ps1
& .\scripts\run_preparation.ps1
& .\scripts\run_models.ps1
```

The first script uses the local raw archive or downloads it from UCI when needed. Preparation writes cleaned transactions, baskets, and RFM features. Training runs the Weka experiments, compares models on validation, and produces tables and figures. See the [cleaning policy](docs/data_preparation_policy.md) and [experiment report](docs/experiment_report.md).

Run the tests independently with `& $env:CODEX_PRIMARY_RUNTIME_PYTHON -B -m unittest discover -s tests -v`.

## Project files

| Directory | Contents |
|---|---|
| `configs/`, `src/`, `scripts/`, `tests/` | Configuration, Python and Java source, PowerShell entry points, and tests |
| `data/raw/`, `data/processed/` | Original workbook and metadata, derived basket and RFM data |
| `results/experiments/`, `results/models/` | Weka inputs, experiment logs, frozen models, and evaluation lock |
| `results/tables/`, `results/figures/` | Audit and evaluation tables, charts in SVG and PNG |
| `docs/`, `report/` | Methodology and research report |

Progress and remaining work are tracked in [TODO.md](TODO.md). Dataset source: [UCI Online Retail](https://doi.org/10.24432/C5BW33), CC BY 4.0.
