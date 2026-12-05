"""B5: Apriori vs FP-Growth timing and memory, with itemset mining timed separately from rule generation (TODO Stage 6).

Machine-specific measurements; they describe this setup, not the algorithms in general.
The Java side is src/WekaTimingBench.java (one fit per JVM, configured exactly like WekaExperimentBridge.mine).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BENCH = {
    # Same matched subset and supports as the project's paired benchmark (500 train invoices, seed 42).
    "matched_supports": [0.02, 0.05],
    "matched_repeats": 5,
    # Full train at the protocol supports. Apriori gets a longer budget than the protocol's 45 s, to see whether it
    # finishes at all; a timeout skips the remaining repeats at that support, as in the protocol.
    "full_supports": [0.01, 0.02, 0.05],
    "full_repeats": {"fpgrowth": 5, "apriori": 3},
    "full_timeout_seconds": {"fpgrowth": 120, "apriori": 900},
    # Scaling: nested random train subsets (one permutation, seed 42), fixed relative support.
    "scaling_sizes": [500, 1000, 2000, 4000, 8000, 11044],
    "scaling_support": 0.02,
    "scaling_repeats": 3,
    "scaling_timeout_seconds": 300,
    "seed": 42,
    "jvm_heap": "4g",
    "jvm_options": ["-XX:+UseSerialGC"],
}
ALGORITHMS = ["apriori", "fpgrowth"]


def nested_subsets(n_total: int, sizes: list[int], seed: int) -> dict[int, np.ndarray]:
    """Sorted row indices for each size; every smaller subset is contained in every larger one."""
    order = np.random.default_rng(seed).permutation(n_total)
    return {size: np.sort(order[:size]) for size in sizes if size <= n_total}


def plan(datasets: list[tuple[str, float, int, dict]]) -> list[dict]:
    """Runs in repeat-major order, alternating which algorithm goes first, like the project's paired benchmark.

    datasets: [(dataset_name, support, repeats_per_algorithm_or_dict, timeouts_by_algorithm)]
    """
    runs = []
    longest = max(max(r.values()) if isinstance(r, dict) else r for _, _, r, _ in datasets)
    for repeat in range(longest):
        order = ALGORITHMS if repeat % 2 == 0 else ALGORITHMS[::-1]
        for name, support, repeats, timeouts in datasets:
            for algorithm in order:
                limit = repeats[algorithm] if isinstance(repeats, dict) else repeats
                if repeat < limit:
                    runs.append({"dataset": name, "support": support, "algorithm": algorithm, "repeat": repeat,
                                 "timeout_seconds": timeouts[algorithm]})
    return runs


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Median (and range) per dataset, support and algorithm, over completed repeats only."""
    keys = ["dataset", "n_transactions", "requested_support", "algorithm"]
    done = runs.loc[runs["status"].eq("completed")]
    if done.empty:
        return pd.DataFrame()
    stats = done.groupby(keys).agg(
        repeats=("total_ms", "size"), total_ms_median=("total_ms", "median"), total_ms_min=("total_ms", "min"),
        total_ms_max=("total_ms", "max"), mining_ms_median=("mining_ms", "median"),
        generation_ms_median=("generation_ms", "median"), peak_heap_mb_median=("peak_heap_mb", "median"),
        retained_heap_mb_median=("retained_heap_mb", "median"), frequent_itemsets=("frequent_itemsets", "first"),
        max_itemset_length=("max_itemset_length", "first"), rules=("rules", "first")).reset_index()
    stats["generation_share"] = stats["generation_ms_median"] / stats["total_ms_median"]
    timeouts = runs.loc[runs["status"].eq("timeout")].groupby(keys[:1] + ["requested_support", "algorithm"]).size()
    stats["timeouts"] = [int(timeouts.get((d, s, a), 0)) for d, s, a in
                         zip(stats["dataset"], stats["requested_support"], stats["algorithm"])]
    return stats


def agreement(runs: pd.DataFrame) -> pd.DataFrame:
    """Where both algorithms completed: identical itemset and rule counts in every repeat?"""
    done = runs.loc[runs["status"].eq("completed")]
    rows = []
    for (dataset, support), part in done.groupby(["dataset", "requested_support"]):
        algorithms = set(part["algorithm"])
        both = algorithms == set(ALGORITHMS)
        same = both and part["frequent_itemsets"].nunique() == 1 and part["rules"].nunique() == 1
        rows.append({"dataset": dataset, "requested_support": support, "both_completed": both,
                     "identical_itemsets_and_rules": bool(same),
                     "frequent_itemsets": int(part["frequent_itemsets"].iloc[0]), "rules": int(part["rules"].iloc[0])})
    return pd.DataFrame(rows)


def speed_ratio(summary: pd.DataFrame) -> pd.DataFrame:
    """Apriori / FP-Growth ratios of median total time, mining time and peak heap, where both completed."""
    wide = summary.pivot_table(index=["dataset", "n_transactions", "requested_support"], columns="algorithm",
                               values=["total_ms_median", "mining_ms_median", "peak_heap_mb_median"])
    wide = wide.dropna()
    out = pd.DataFrame({
        "time_ratio": wide[("total_ms_median", "apriori")] / wide[("total_ms_median", "fpgrowth")],
        "mining_ratio": wide[("mining_ms_median", "apriori")] / wide[("mining_ms_median", "fpgrowth")],
        "peak_heap_ratio": wide[("peak_heap_mb_median", "apriori")] / wide[("peak_heap_mb_median", "fpgrowth")],
    })
    return out.reset_index()
