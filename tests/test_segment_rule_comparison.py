import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.model_metrics import decode_rules, rule_index
from src.segment_rule_comparison import (add_counts, bh_adjust, compare_confidence, exact_mcnemar_p, membership,
                                         overlap_summary, paired_outcomes, two_proportion_p, why_not_selected)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "configs/experiment_protocol.json").read_text(encoding="utf-8"))


def rules(*pairs):
    return pd.DataFrame({"antecedent": [a for a, _ in pairs], "consequent": [c for _, c in pairs]})


def test_membership_and_overlap():
    table = membership({"global_identified": rules(("a", "b"), ("b", "a")), "Segment_1": rules(("a", "b"), ("c", "d")),
                        "Segment_2": rules(("a", "b"))})
    assert len(table) == 3
    overlap = overlap_summary(table, ["global_identified", "Segment_1", "Segment_2"]).set_index("selected_in")["rules"]
    assert overlap["global_identified + Segment_1 + Segment_2"] == 1
    assert overlap["global_identified"] == 1 and overlap["Segment_1"] == 1


def test_add_counts_recounts_confidence_and_lift():
    baskets = [{"a", "b"}, {"a", "b"}, {"a"}, {"b"}, {"c"}]
    table = add_counts(rules(("a", "b")), baskets, "x")
    row = table.iloc[0]
    assert (row["x_count_a"], row["x_count_b"], row["x_count_ab"], row["x_n"]) == (3, 3, 2, 5)
    assert row["x_confidence"] == pytest.approx(2 / 3)
    assert row["x_lift"] == pytest.approx((2 / 3) / (3 / 5))


def test_two_proportion_and_bh():
    p = two_proportion_p([50, 30], [100, 100], [50, 60], [100, 100])
    assert p[0] == pytest.approx(1.0) and p[1] < 0.001
    assert bh_adjust([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.04, 0.04])
    assert len(bh_adjust([])) == 0


def segment_table(s1_ab, s1_a, s2_ab, s2_a, v1=(10, 20), v2=(2, 20)):
    return pd.DataFrame({"antecedent": ["a"], "consequent": ["b"],
                         "Segment_1_train_count_ab": [s1_ab], "Segment_1_train_count_a": [s1_a],
                         "Segment_1_train_confidence": [s1_ab / s1_a],
                         "Segment_2_train_count_ab": [s2_ab], "Segment_2_train_count_a": [s2_a],
                         "Segment_2_train_confidence": [s2_ab / s2_a],
                         "Segment_1_validation_count_a": [v1[1]], "Segment_1_validation_confidence": [v1[0] / v1[1]],
                         "Segment_2_validation_count_a": [v2[1]], "Segment_2_validation_confidence": [v2[0] / v2[1]]})


def test_compare_confidence_flags_and_checks_direction_later():
    out = compare_confidence(segment_table(80, 100, 20, 100)).iloc[0]
    assert out["testable"] and out["significant"] and out["validation_checkable"] and out["same_direction_in_validation"]
    reversed_later = compare_confidence(segment_table(80, 100, 20, 100, v1=(2, 20), v2=(10, 20))).iloc[0]
    assert reversed_later["significant"] and not reversed_later["same_direction_in_validation"]


def test_compare_confidence_skips_thin_antecedents():
    out = compare_confidence(segment_table(20, 25, 2, 25)).iloc[0]   # 25 < 30 antecedent baskets
    assert not out["testable"] and not out["significant"] and np.isnan(out["q_value"])


def test_why_not_selected_names_the_failed_thresholds():
    table = pd.DataFrame({"in_Segment_2": [True, False, False, False],
                          "Segment_2_train_count_ab": [50, 10, 50, 10],
                          "Segment_2_train_confidence": [0.5, 0.5, 0.2, 0.2],
                          "Segment_2_train_lift": [3.0, 3.0, 3.0, 3.0]})
    reasons = why_not_selected(table, "Segment_2", 32, PROTOCOL, 0.3).tolist()
    assert reasons == ["selected", "joint count", "confidence", "joint count + confidence"]


def test_paired_outcomes_and_mcnemar():
    train = [{"a", "b"}] * 5 + [{"a", "c"}] * 5
    pool = decode_rules(pd.DataFrame({"antecedent": ["a", "a"], "consequent": ["b", "c"], "count_a": [10, 10],
                                      "count_b": [5, 5], "count_ab": [5, 5], "n_transactions": [10, 10]}), train)
    global_index = rule_index(pool.iloc[[0]])          # recommends b
    segment_indexes = {"Segment_1": rule_index(pool.iloc[[1]])}  # recommends c
    cases = [("1", {"a"}, "b"), ("2", {"a"}, "c")]
    out = paired_outcomes(cases, {"1": "Segment_1", "2": "Segment_1"}, global_index, segment_indexes, ["z"], k=1)
    assert out["global_hit"].tolist() == [True, False] and out["segment_hit"].tolist() == [False, True]
    assert out["lists_differ"].all()
    assert exact_mcnemar_p(5, 5) == pytest.approx(1.0)
    assert exact_mcnemar_p(0, 6) == pytest.approx(2 / 64)
    assert exact_mcnemar_p(0, 0) == 1.0
