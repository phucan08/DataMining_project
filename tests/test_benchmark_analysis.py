import pandas as pd
import pytest

from src.benchmark_analysis import agreement, nested_subsets, plan, speed_ratio, summarize


def test_nested_subsets_are_nested_and_sorted():
    subsets = nested_subsets(100, [10, 40, 100, 500], seed=42)
    assert sorted(subsets) == [10, 40, 100]          # sizes above the total are dropped
    assert set(subsets[10]) <= set(subsets[40]) <= set(subsets[100])
    assert list(subsets[40]) == sorted(subsets[40]) and len(set(subsets[100])) == 100


def test_plan_alternates_algorithm_order_and_respects_repeats():
    runs = plan([("full", 0.01, {"apriori": 1, "fpgrowth": 3}, {"apriori": 900, "fpgrowth": 120})])
    assert [(r["algorithm"], r["repeat"]) for r in runs] == [("apriori", 0), ("fpgrowth", 0), ("fpgrowth", 1), ("fpgrowth", 2)]
    runs = plan([("matched", 0.02, 2, {"apriori": 1, "fpgrowth": 1})])
    assert [r["algorithm"] for r in runs] == ["apriori", "fpgrowth", "fpgrowth", "apriori"]
    assert runs[0]["timeout_seconds"] == 1


def run(algorithm, total, generation, itemsets=10, rules=20, status="completed", repeat=0):
    return {"dataset": "matched", "n_transactions": 500, "requested_support": 0.02, "algorithm": algorithm, "repeat": repeat,
            "status": status, "total_ms": total, "generation_ms": generation, "mining_ms": None if total is None else total - generation,
            "peak_heap_mb": None if total is None else total / 10, "retained_heap_mb": 1.0, "frequent_itemsets": itemsets, "max_itemset_length": 3,
            "rules": rules}


def test_summary_uses_medians_of_completed_runs_and_counts_timeouts():
    runs = pd.DataFrame([run("apriori", 100, 2, repeat=0), run("apriori", 300, 2, repeat=1),
                         run("apriori", None, None, status="timeout", repeat=2),
                         run("fpgrowth", 10, 1), run("fpgrowth", 30, 1, repeat=1)])
    summary = summarize(runs).set_index("algorithm")
    assert summary.loc["apriori", "total_ms_median"] == 200 and summary.loc["apriori", "repeats"] == 2
    assert summary.loc["apriori", "timeouts"] == 1 and summary.loc["fpgrowth", "timeouts"] == 0
    assert summary.loc["fpgrowth", "generation_share"] == pytest.approx(1 / 20)
    ratio = speed_ratio(summarize(runs)).iloc[0]
    assert ratio["time_ratio"] == pytest.approx(10.0)


def test_agreement_requires_both_algorithms_and_equal_counts():
    same = pd.DataFrame([run("apriori", 100, 2), run("fpgrowth", 10, 1)])
    assert agreement(same).iloc[0]["identical_itemsets_and_rules"]
    different = pd.DataFrame([run("apriori", 100, 2, rules=21), run("fpgrowth", 10, 1)])
    assert not agreement(different).iloc[0]["identical_itemsets_and_rules"]
    alone = pd.DataFrame([run("fpgrowth", 10, 1)])
    assert not agreement(alone).iloc[0]["both_completed"]
