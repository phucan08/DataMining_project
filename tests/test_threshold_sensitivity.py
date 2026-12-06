import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_experiments import select_rules  # noqa: E402
from src.model_metrics import decode_rules  # noqa: E402
from src.threshold_sensitivity import (filter_rules, inner_split, minimum_count, plateau, protocol_grid,  # noqa: E402
                                       rules_at_support, score_configs, transactions_text,
                                       with_mined_support)

PROTOCOL = json.loads((ROOT / "configs/experiment_protocol.json").read_text(encoding="utf-8"))

# 20 baskets: a and b often together, c with a sometimes, d alone.
BASKETS = [{"a", "b"}] * 8 + [{"a", "c"}] * 3 + [{"a", "b", "c"}] * 2 + [{"b"}] * 2 + [{"d"}] * 5


@pytest.fixture
def pool():
    raw = pd.DataFrame({"antecedent": ["a", "b", "a", "c", "a|b", "a|c"], "consequent": ["b", "a", "c", "a", "c", "b"],
                        "count_a": [13, 12, 13, 5, 10, 5], "count_b": [12, 13, 5, 13, 5, 12],
                        "count_ab": [10, 10, 5, 5, 2, 2], "n_transactions": [20] * 6})
    return with_mined_support(decode_rules(raw, BASKETS), 0.1)


def no_floor(protocol=PROTOCOL):
    relaxed = json.loads(json.dumps(protocol))
    relaxed["rules"]["minimum_absolute_count"] = 1
    return relaxed


def test_minimum_count_matches_bridge_ceiling():
    assert minimum_count(0.01, 11044) == 111 and minimum_count(0.02, 11044) == 221 and minimum_count(0.05, 11044) == 553
    assert minimum_count(0.1, 20) == 2  # exact products are not pushed up by float error


def test_rules_at_support_is_a_count_filter_and_refuses_below_the_pool(pool):
    assert len(rules_at_support(pool, 0.25)) == 4      # count_ab >= 5
    assert len(rules_at_support(pool, 0.5)) == 2       # count_ab >= 10
    with pytest.raises(ValueError):
        rules_at_support(pool, 0.05)                   # below the support the pool was mined at
    pool.attrs.clear()
    with pytest.raises(ValueError):
        rules_at_support(pool, 0.5)                    # pool does not say what support it was mined at


def test_filter_matches_the_project_selection(pool):
    for support, length, confidence in [(0.1, 2, 0.3), (0.1, 3, 0.3), (0.25, 2, 0.5)]:
        ours = filter_rules(rules_at_support(pool, support), length, confidence, PROTOCOL)
        theirs = select_rules(rules_at_support(pool, support), support, length, confidence, PROTOCOL)
        assert ours.index.equals(theirs.index)


def test_score_configs_counts_hits():
    pool = decode_rules(pd.DataFrame({"antecedent": ["a"], "consequent": ["b"], "count_a": [13], "count_b": [12],
                                      "count_ab": [10], "n_transactions": [20]}), BASKETS)
    pool = with_mined_support(pool, 0.25)
    cases = [("1", {"a"}, "b"), ("2", {"a"}, "z")]
    scores = score_configs(pool, [(0.25, 2, 0.3)], cases, ["d", "c"], no_floor())
    assert scores.iloc[0][["rule_count", "hits", "baskets_with_rule_recommendation"]].tolist() == [1, 1, 2]


def test_protocol_grid_has_18_rows_and_documented_tie_break(pool):
    # one basket that no rule or popular item can hit, so all 18 configurations tie on hits (0)
    grid = protocol_grid(with_mined_support(pool, 0.01), [("1", {"zz"}, "q")], ["d"], no_floor())
    assert len(grid) == 18 and grid["hits"].eq(0).all()
    # tie-break: fewer rules, then shorter rules, then higher support, then higher confidence
    assert grid.iloc[0][["min_support", "max_len", "min_confidence"]].tolist() == [0.05, 2, 0.7]
    assert grid["rule_count"].is_monotonic_increasing


def test_plateau_range():
    curve = pd.DataFrame({"min_confidence": [0.1, 0.2, 0.3, 0.4], "hits": [100, 100, 98, 80]})
    assert plateau(curve, "min_confidence", 100, 3) == (0.1, 0.3)


def test_inner_split_uses_train_only_and_writes_bridge_format():
    baskets = pd.DataFrame({"InvoiceNo": ["1", "2", "3", "4"], "Split": ["train", "train", "train", "validation"],
                            "InvoiceTimestamp": ["2011-01-05", "2011-06-02", "2011-07-30", "2011-08-03"]})
    grouped = {"1": {"b", "a"}, "2": {"c"}, "3": {"a", "c"}, "4": {"a"}}
    split = inner_split(baskets, grouped, "2011-06-01")
    assert split["inner_train"]["ids"] == ["1"] and split["inner_holdout"]["ids"] == ["2", "3"]
    assert transactions_text(split["inner_holdout"]["transactions"], ["a", "b", "c"]) == "2\n0 2\n"
