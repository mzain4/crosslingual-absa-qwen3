"""Reproduce the historical single-run Protocol A results from saved counts."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

DOMAINS = ("food", "laptop", "phone")
LANGUAGES = ("en", "de", "fr", "ar", "hi", "sw")
TASKS = ("tasd", "uabsa")
RECORDED = Path(__file__).resolve().parents[1] / "outputs/historical-protocol-a/recorded_results.json.gz"


def bootstrap(groups, intervals):
    import numpy as np

    within = {}
    transfer = {}
    for group in groups:
        counts = np.asarray(group["counts"], dtype=np.int64)
        domain, lang = group["domain"], group["language"]
        if group["kind"] == "within":
            within[group["strategy"], domain, lang, group["task"]] = counts
        else:
            transfer[group["training_domain"], domain, lang] = counts
    for domain in DOMAINS:
        for lang in LANGUAGES:
            transfer[domain, domain, lang] = within[2, domain, lang, "uabsa"]

    def f1(totals):
        denominator = totals[..., 1] + totals[..., 2]
        return np.divide(200 * totals[..., 0], denominator,
                         out=np.zeros_like(denominator, dtype=float), where=denominator != 0)

    repeats, seed = 2000, 20261021
    rng = np.random.default_rng(seed)
    differences = np.zeros((repeats, 3), dtype=np.float64)
    for domain in DOMAINS:
        n = 532 if domain == "laptop" else 522
        weights = rng.multinomial(n, np.full(n, 1 / n), size=repeats).astype(np.float64)
        values = np.stack([within[s, domain, lang, task] for task in TASKS
                           for s in (2, 1) for lang in LANGUAGES], axis=1)
        scores = f1((weights @ values.reshape(n, -1)).reshape(repeats, 2, 2, 6, 3))
        differences[:, :2] += (scores[:, :, 0, :] - scores[:, :, 1, :]).sum(axis=2) / 18

        values = np.stack([transfer[s, domain, lang] for s in DOMAINS for lang in LANGUAGES], axis=1)
        scores = f1((weights @ values.reshape(n, -1)).reshape(repeats, 3, 6, 3))
        diagonal = scores[:, DOMAINS.index(domain), :]
        for i, source in enumerate(DOMAINS):
            if source != domain:
                differences[:, 2] += (scores[:, i, :] - diagonal).sum(axis=1) / 36

    calculated = np.quantile(differences, [.025, .975], axis=0).T
    if not np.allclose(calculated, [row["ci95"] for row in intervals], atol=1e-10, rtol=0):
        raise ValueError("Historical bootstrap intervals differ from the frozen intervals")
    return {"replicates": repeats, "seed": seed, "matches_frozen_intervals": True,
            "interpretation": "Fixed-model review sampling only",
            "ci95": {row["contrast"]: values.tolist()
                     for row, values in zip(intervals, calculated)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="recompute the three frozen intervals (needs NumPy)")
    args = parser.parse_args()
    with gzip.open(RECORDED, "rt", encoding="utf-8") as stream:
        recorded = json.load(stream)

    groups = recorded["groups"]
    if recorded["protocol"] != "A" or len(groups) != 142:
        raise ValueError("Expected the 142 historical Protocol A count groups")
    for group in groups:
        tp, predicted, gold = map(sum, zip(*group["counts"]))
        score = 200 * tp / (predicted + gold) if predicted + gold else 0.0
        if abs(score - group["f1"]) >= 1e-9:
            raise ValueError("Historical review counts do not match the recorded F1")

    rows = recorded["group_rows"]
    systems = sorted({row["system"] for row in rows})
    means = {
        task: {system: mean(row["raw_f1"] for row in rows if row["system"] == system and row["task"] == task)
               for system in systems}
        for task in TASKS
    }
    matrix = recorded["cross_matrix"]
    cross = mean(row["f1"] for row in matrix if row["training_domain"] != row["test_domain"])
    within = mean(row["f1"] for row in matrix if row["training_domain"] == row["test_domain"])
    zero = means["uabsa"]["Qwen3 M1 zero-shot"]
    result = {"protocol": "A", "means": means, "cross": cross, "within": within,
              "cross_minus_within": cross - within, "zero_shot": zero,
              "cross_minus_zero": cross - zero, "review_count_groups_verified": len(groups)}
    if args.bootstrap:
        result["bootstrap"] = bootstrap(groups, recorded["intervals"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
