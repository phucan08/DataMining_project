"""Rebuild WekaExperimentBridge inputs from committed data only, for local Weka runs.

Writes to build/weka_inputs/ (git-ignored), never to results/. Mirrors export_model_inputs.py,
but reconstructs the train product catalog from basket_items.csv.gz and RFM features with make_rfm,
because product_catalog_train.csv and rfm_train_features.csv are not in the repository.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import make_rfm  # noqa: E402


def main(root: Path = ROOT) -> dict:
    processed = root / "data/processed"
    output = root / "build/weka_inputs"
    output.mkdir(parents=True, exist_ok=True)

    items = pd.read_csv(processed / "basket_items.csv.gz", usecols=["InvoiceNo", "StockCode", "Split"],
                        dtype={"InvoiceNo": "string", "StockCode": "string"})
    codes = sorted(items.loc[items["Split"].eq("train"), "StockCode"].unique())
    with np.load(processed / "basket_train_coordinates.npz") as matrix:
        shape = tuple(int(v) for v in matrix["shape"])
        pairs = list(zip(matrix["row_indices"].tolist(), matrix["column_indices"].tolist()))
    if shape[1] != len(codes):
        raise AssertionError(f"Catalog rebuild has {len(codes)} codes but the train matrix has {shape[1]} columns.")
    (output / "product_codes.txt").write_text("\n".join(codes) + "\n", encoding="utf-8")

    rows = [[] for _ in range(shape[0])]
    for r, c in pairs:
        rows[r].append(c)
    text = [" ".join(str(item) for item in sorted(row)) for row in rows]
    (output / "train_transactions.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    subset = np.sort(np.random.default_rng(42).choice(len(rows), size=500, replace=False))
    (output / "paired_subset_transactions.txt").write_text("\n".join(text[i] for i in subset) + "\n", encoding="utf-8")

    baskets = pd.read_csv(processed / "baskets.csv", dtype={"InvoiceNo": "string", "CustomerID": "string"},
                          parse_dates=["InvoiceTimestamp"])
    policy = json.loads((root / "configs/cleaning_policy.json").read_text(encoding="utf-8"))
    _, features, _ = make_rfm(baskets, policy)
    features.to_csv(output / "rfm_train_features.csv", index=False)

    summary = {"train_baskets": len(rows), "product_vocabulary": len(codes), "rfm_customers": len(features),
               "output": str(output.relative_to(root))}
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
