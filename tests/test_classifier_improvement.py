import math

import numpy as np
import pandas as pd
import pytest

from src.classifier_improvement import (FEATURES, INITIAL, comparisons, compare, configurations, corrected_t, holm,
                                        select, t_quantile, t_two_sided_p)


def test_t_distribution_matches_tables():
    assert t_two_sided_p(2.0, 10) == pytest.approx(0.07339, abs=1e-5)
    assert t_two_sided_p(2.2281, 10) == pytest.approx(0.05, abs=1e-4)
    assert t_two_sided_p(0.0, 5) == pytest.approx(1.0)
    assert t_quantile(0.975, 99) == pytest.approx(1.9842, abs=1e-4)
    assert t_quantile(0.975, 9) == pytest.approx(2.2622, abs=1e-4)


def test_corrected_t_reduces_to_one_sample_t_without_correction():
    d = np.array([0.02, 0.01, 0.03, -0.01, 0.02, 0.00, 0.04, 0.01])
    plain = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    assert corrected_t(d, 0.0)["t"] == pytest.approx(plain)
    # The correction for overlapping training sets widens the interval, so |t| falls.
    assert abs(corrected_t(d, 1 / 9)["t"]) < abs(plain)


def test_corrected_t_constant_differences():
    assert corrected_t(np.zeros(10), 1 / 9)["p"] == 1.0
    assert corrected_t(np.full(10, 0.01), 1 / 9)["p"] == pytest.approx(0.0, abs=1e-12)


def test_holm():
    assert list(holm([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06])
    assert list(holm([0.5, 0.9])) == pytest.approx([1.0, 1.0])  # adjusted p-values never decrease


def test_design_is_complete_and_consistent():
    names = {c["config"] for c in configurations()}
    assert len(names) == len(configurations()) == 1 + 3 * (len(FEATURES) + 1)
    assert "|".join(INITIAL) in names
    for item in comparisons():
        assert item["candidate"] in names and item["reference"] in names and item["candidate"] != item["reference"]


def folds_for(config, values):
    return pd.DataFrame({"config": config, "repeat": np.repeat(range(2), 5), "fold": list(range(5)) * 2,
                         "auc": values, "accuracy": values, "f1": values, "precision": values, "recall": values,
                         "build_ms": 1.0, "predict_ms": 1.0})


def test_compare_pairs_by_fold_and_refuses_mismatched_folds():
    a = folds_for("A|rfm", np.linspace(0.70, 0.79, 10))
    b = folds_for("B|rfm", np.linspace(0.70, 0.79, 10) - 0.01)
    table = compare(pd.concat([a, b]), [{"family": "x", "candidate": "A|rfm", "reference": "B|rfm"}], 1 / 9)
    assert table.loc[0, "auc_mean_difference"] == pytest.approx(0.01)
    assert table.loc[0, "auc_p"] == pytest.approx(0.0, abs=1e-12)  # identical paired difference in every fold
    with pytest.raises(ValueError, match="same folds"):
        compare(pd.concat([a, b.iloc[:9]]), [{"family": "x", "candidate": "A|rfm", "reference": "B|rfm"}], 1 / 9)


def test_select_ignores_baseline_and_breaks_ties_by_build_time():
    summary = pd.DataFrame({"config": ["BASELINE|rfm", "A|rfm", "B|rfm"], "auc": [0.9, 0.75, 0.75],
                            "build_ms": [1.0, 50.0, 10.0]})
    assert select(summary) == "B|rfm"
