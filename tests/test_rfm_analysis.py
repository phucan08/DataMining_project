import numpy as np
import pandas as pd
import pytest

from src.rfm_analysis import attach_segments, box_stats, cluster_overview, compare_assignments, name_segments


def test_box_stats_flags_tukey_outliers_on_raw_scale():
    stats = box_stats([1, 2, 3, 4, 100], log1p=False)
    assert (stats["q1"], stats["median"], stats["q3"]) == (2.0, 3.0, 4.0)
    assert stats["whisker_high"] == 4.0 and stats["n_outliers"] == 1
    assert list(stats["outliers"]) == [100.0]


def test_box_stats_log_scale_round_trips_median():
    stats = box_stats([0, 9, 99], log1p=True)
    assert stats["median"] == pytest.approx(np.log1p(9))
    assert stats["median_raw"] == pytest.approx(9)
    assert stats["min_raw"] == 0 and stats["max_raw"] == 99


def test_box_stats_rejects_empty_and_negative():
    with pytest.raises(ValueError):
        box_stats([])
    with pytest.raises(ValueError):
        box_stats([1, -1])


def rfm_frame():
    return pd.DataFrame({"CustomerID": pd.array(["a", "b", "c"], dtype="string"),
                         "Recency": [1, 50, 100], "Frequency": [5, 1, 1], "Monetary": [500.0, 20.0, 30.0]})


def test_attach_segments_requires_exact_alignment():
    rfm = rfm_frame()
    ok = attach_segments(rfm, pd.DataFrame({"CustomerID": ["a", "b", "c"], "Segment": ["S1", "S2", "S2"]}))
    assert ok["Segment"].tolist() == ["S1", "S2", "S2"]
    with pytest.raises(ValueError, match="unlabeled"):
        attach_segments(rfm, pd.DataFrame({"CustomerID": ["a", "b"], "Segment": ["S1", "S2"]}))
    with pytest.raises(ValueError, match="unknown"):
        attach_segments(rfm, pd.DataFrame({"CustomerID": ["a", "b", "c", "z"], "Segment": ["S1", "S2", "S2", "S1"]}))
    with pytest.raises(ValueError, match="duplicate"):
        attach_segments(rfm, pd.DataFrame({"CustomerID": ["a", "a", "b", "c"], "Segment": ["S1"] * 4}))


def test_cluster_overview_counts_only_identified_train_baskets():
    segmented = attach_segments(rfm_frame(), pd.DataFrame({"CustomerID": ["a", "b", "c"], "Segment": ["S1", "S2", "S2"]}))
    baskets = pd.DataFrame({
        "CustomerID": pd.array(["a", "a", "b", "c", None, "a"], dtype="string"),
        "Split": ["train", "train", "train", "train", "train", "validation"],
        "PurchaseValueMicroGBP": [3_000_000, 1_000_000, 2_000_000, 2_000_000, 9_000_000, 7_000_000],
    })
    overview = cluster_overview(segmented, baskets).set_index("Segment")
    assert overview.loc["S1", "customers"] == 1 and overview.loc["S2", "customers"] == 2
    assert overview.loc["S1", "train_baskets"] == 2 and overview.loc["S2", "train_baskets"] == 2
    assert overview.loc["S1", "gross_value_gbp"] == 4.0
    assert overview["gross_value_share"].sum() == pytest.approx(1.0)
    assert overview.loc["S2", "median_recency"] == 75


def test_name_segments_orders_by_median_monetary_not_raw_number():
    rfm = rfm_frame()  # a spends 500, b 20, c 30
    named = name_segments(rfm, ["a", "b", "c"], [1, 0, 0]).set_index("CustomerID")
    assert named.loc["a", "Segment"] == "Segment_1" and named.loc["b", "Segment"] == "Segment_2"
    with pytest.raises(ValueError):
        name_segments(rfm, ["a", "b"], [0, 1])
    with pytest.raises(ValueError):
        name_segments(rfm, ["a", "b", "zz"], [0, 1, 1])


def test_compare_assignments_reports_differences_and_coverage():
    official = pd.DataFrame({"CustomerID": ["a", "b", "c"], "Segment": ["S1", "S2", "S2"]})
    assert compare_assignments(official, official.copy())["identical"] is True
    changed = pd.DataFrame({"CustomerID": ["a", "b", "d"], "Segment": ["S1", "S1", "S2"]})
    report = compare_assignments(official, changed)
    assert report["label_differences"] == 1 and report["example_differences"] == ["b"]
    assert report["only_in_official"] == 1 and report["only_in_rebuilt"] == 1 and report["identical"] is False
