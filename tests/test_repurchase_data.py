import math

import numpy as np
import pandas as pd
import pytest

from src.repurchase_data import (FEATURE_SETS, assign_segments, rfm_scaler, segment_centroids, snapshot, write_arff)


def basket(invoice, customer, when, value=10.0, products=2, country="United Kingdom", identified=True):
    return {"InvoiceNo": invoice, "CustomerID": customer, "InvoiceTimestamp": when, "Country": country,
            "FullyIdentified": identified, "UniqueProducts": products, "PurchaseValueMicroGBP": int(value * 1_000_000)}


@pytest.fixture
def baskets():
    return pd.DataFrame([
        basket("1", 100.0, "2011-01-01 10:00", value=20, products=4),
        basket("2", 100.0, "2011-01-11 09:00", value=40, products=2),
        basket("3", 200.0, "2011-02-28 23:59", country="France"),
        basket("4", 200.0, "2011-03-01 00:00"),             # exactly at the cutoff: label, not a feature
        basket("5", 100.0, "2011-03-31 00:00"),             # at cutoff + 30 days: outside a 30-day window
        basket("6", 300.0, "2011-02-01 12:00", identified=False),
        basket("7", np.nan, "2011-02-01 12:00"),
    ])


def test_features_use_history_only_and_window_is_half_open(baskets):
    frame = snapshot(baskets, None, "2011-03-01", 30).set_index("CustomerID")
    assert list(frame.index) == ["100", "200"]            # unidentified and missing-ID baskets are left out
    assert frame.loc["200", "frequency"] == 1               # invoice 4 at the cutoff is not history
    assert frame.loc["200", "repurchase"] == "yes"          # ... but it is the label
    assert frame.loc["100", "repurchase"] == "no"           # invoice 5 is at the exclusive window end
    assert frame.loc["100", "monetary_gbp"] == 60
    assert frame.loc["100", "avg_basket_value_gbp"] == 30
    assert frame.loc["100", "avg_basket_products"] == 3


def test_calendar_recency_tenure_and_gaps(baskets):
    frame = snapshot(baskets, None, "2011-03-01", 30).set_index("CustomerID")
    assert frame.loc["200", "recency_days"] == 1            # 23:59 the day before counts as one calendar day
    assert frame.loc["100", "recency_days"] == 49
    assert frame.loc["100", "tenure_days"] == 59
    assert frame.loc["100", "mean_days_between_invoices"] == pytest.approx(9 + 23 / 24)
    assert math.isnan(frame.loc["200", "mean_days_between_invoices"])
    assert frame.loc["100", "invoices_last_90d"] == 2
    assert frame.loc["200", "is_uk"] == "no"


def test_distinct_products_counts_history_items_only(baskets):
    items = pd.DataFrame({"InvoiceNo": ["1", "1", "2", "4"], "StockCode": ["A", "B", "A", "Z"]})
    frame = snapshot(baskets, items, "2011-03-01", 30).set_index("CustomerID")
    assert frame.loc["100", "distinct_products"] == 2
    assert frame.loc["200", "distinct_products"] == 0       # invoice 4 is after the cutoff


def test_label_window_must_fit_in_the_data(baskets):
    with pytest.raises(ValueError, match="after the data ends"):
        snapshot(baskets, None, "2011-03-01", 30, data_end_exclusive="2011-03-20")


def test_segments_are_nearest_train_centroid():
    train = pd.DataFrame({"CustomerID": ["a", "b", "c", "d"], "recency_days": [1, 2, 100, 120],
                          "frequency": [10, 12, 1, 1], "monetary_gbp": [1000, 1500, 20, 30]})
    labels = pd.DataFrame({"CustomerID": ["a", "b", "c", "d"], "Segment": ["Segment_1", "Segment_1", "Segment_2", "Segment_2"]})
    scaler = rfm_scaler(train)
    centroids = segment_centroids(train, labels, scaler)
    assert list(assign_segments(train, centroids, scaler)) == list(labels["Segment"])
    new = pd.DataFrame({"recency_days": [3, 90], "frequency": [9, 2], "monetary_gbp": [900, 40]})
    assert list(assign_segments(new, centroids, scaler)) == ["Segment_1", "Segment_2"]
    with pytest.raises(ValueError, match="no segment"):
        segment_centroids(train, labels.iloc[:3], scaler)


def test_arff_has_class_last_missing_values_and_checked_nominals(tmp_path):
    frame = pd.DataFrame({"recency_days": [5, 7], "frequency": [1, 3], "monetary_gbp": [10.5, 20.0],
                          "mean_days_between_invoices": [np.nan, 2.5], "is_uk": ["yes", "no"], "repurchase": ["no", "yes"]})
    text = write_arff(frame, FEATURE_SETS["rfm"] + ["mean_days_between_invoices", "is_uk"], tmp_path / "x.arff", "x").read_text()
    lines = text.splitlines()
    attributes = [line for line in lines if line.startswith("@attribute")]
    assert attributes[-1] == "@attribute repurchase {no,yes}"
    assert "@attribute is_uk {no,yes}" in attributes
    assert lines[-2:] == ["5,1,10.5,?,yes,no", "7,3,20.0,2.5,no,yes"]
    frame.loc[0, "is_uk"] = "maybe"
    with pytest.raises(ValueError, match="is_uk"):
        write_arff(frame, ["is_uk"], tmp_path / "y.arff", "y")
