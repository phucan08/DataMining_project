import pandas as pd
import pytest

from src.model_metrics import decode_rules, evaluate_rule_stability
from src.rule_review import (add_review_flags, code_distance, code_family, ranking_comparison, shortlist,
                             summarize_flags, three_item_improvement)


def test_code_family_and_distance():
    assert code_family("85099B") == code_family("85099C") == "85099"
    assert code_family("POST") == "POST"
    assert code_distance("22697", "22699") == 2
    assert code_distance("85099B", "85099C") is None


def rule(a, c, count_ab, confidence, lift, val_count, val_conf, val_lift):
    return {"antecedent": a, "consequent": c, "count_ab": count_ab, "confidence": confidence, "lift": lift,
            "validation_count_ab": val_count, "validation_confidence": val_conf, "validation_lift": val_lift}


@pytest.fixture
def rules():
    return pd.DataFrame([
        rule("22697", "22699", 480, 0.75, 12.0, 120, 0.76, 13.0),   # holds; reverse below; neighbours
        rule("22699", "22697", 480, 0.70, 12.0, 120, 0.72, 13.0),
        rule("85099C", "85099B", 360, 0.64, 5.8, 100, 0.65, 5.1),   # same family
        rule("22916", "22917", 170, 0.92, 55.0, 12, 1.00, 197.0),   # rare high-lift (thin later evidence)
        rule("20725", "21212", 150, 0.31, 3.0, 40, 0.20, 2.0),      # weakened later
    ])


def test_flags_mark_each_review_question(rules):
    flagged = add_review_flags(rules).set_index(["antecedent", "consequent"])
    assert flagged.loc[("22697", "22699"), "has_reverse"] and flagged.loc[("22697", "22699"), "code_neighbour"]
    assert flagged.loc[("85099C", "85099B"), "same_code_family"]
    assert flagged.loc[("22916", "22917"), "rare_high_lift"] and flagged.loc[("22916", "22917"), "thin_later_evidence"]
    weak = flagged.loc[("20725", "21212")]
    assert weak["weakened_later"] and not weak["thin_later_evidence"] and not weak["holds_later"]
    # thin and weakened are exclusive, and holds is everything else
    assert not (flagged["thin_later_evidence"] & flagged["weakened_later"]).any()
    assert flagged["holds_later"].sum() == 3


def test_summary_counts_pairs_not_directions(rules):
    summary = summarize_flags(add_review_flags(rules)).set_index("check")["rules"]
    assert summary["Selected rules"] == 5 and summary["Distinct product pairs"] == 4
    assert summary["Rules whose reverse is also selected"] == 2


def test_shortlist_keeps_one_direction_per_pair_and_only_holding_rules(rules):
    short = shortlist(add_review_flags(rules))
    assert short["pair"].is_unique
    assert ("22697", "22699") in set(zip(short["antecedent"], short["consequent"]))  # higher-confidence direction
    assert not {"22916", "20725"} & set(short["antecedent"])


def test_ranking_comparison_reports_both_rankings(rules):
    table = ranking_comparison(add_review_flags(rules), top=2).set_index("ranking")
    assert table.loc["top by lift", "thin_later_evidence"] == 1
    assert table.loc["top by joint count", "thin_later_evidence"] == 0


def test_flags_reject_multi_item_rules(rules):
    rules.loc[0, "antecedent"] = "22697|22698"
    with pytest.raises(ValueError):
        add_review_flags(rules)


def test_three_item_improvement_uses_best_sub_rule():
    baskets = [{"a", "b", "c"}, {"a", "b", "c"}, {"a", "c"}, {"b"}, {"a", "b"}]
    pool = pd.DataFrame({"antecedent": ["a", "b", "a|b"], "consequent": ["c", "c", "c"],
                         "count_a": [4, 4, 3], "count_b": [3, 3, 3], "count_ab": [3, 2, 2], "n_transactions": [5, 5, 5]})
    decoded = decode_rules(pool, baskets)
    three = three_item_improvement(decoded)
    assert len(three) == 1
    assert three.iloc[0]["best_sub_rule_confidence"] == pytest.approx(3 / 4)        # a -> c
    assert three.iloc[0]["improvement"] == pytest.approx(2 / 3 - 3 / 4)
    assert bool(three.iloc[0]["negligible_improvement"])


def test_validation_stability_feeds_flags():
    train = [{"x", "y"}] * 5 + [{"x"}] * 5
    later = [{"x", "y"}] * 2 + [{"x"}] * 8
    decoded = decode_rules(pd.DataFrame({"antecedent": ["x"], "consequent": ["y"], "count_a": [10], "count_b": [5],
                                         "count_ab": [5], "n_transactions": [10]}), train)
    flagged = add_review_flags(evaluate_rule_stability(decoded, later))
    assert bool(flagged.iloc[0]["thin_later_evidence"])  # only 2 joint later baskets
