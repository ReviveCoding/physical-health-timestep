"""Score saved file-endpoint predictions using official C-MAPSS RUL labels. Pure Python."""

import argparse
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean

from cmapss import select_subset
from pht_config import cap_label
from storage import write_json


def rmse(predictions, truth):
    return sqrt(fmean((p - t) ** 2 for p, t in zip(predictions, truth, strict=True)))


def score_predictions(record, truth):
    if record["observation_scope"] != "file_endpoint":
        raise ValueError(
            "Official RUL labels refer to file endpoints; these predictions use earlier prefixes."
        )
    truth = list(truth)
    if not truth or not all(isfinite(t) and t >= 0 for t in truth):
        raise ValueError("Expected finite nonnegative endpoint RUL for every engine.")
    rows = sorted(record["engines"], key=lambda r: r["engine_id"])
    if [row["engine_id"] for row in rows] != list(range(1, len(truth) + 1)):
        raise ValueError("Engine IDs and official endpoint label rows do not match.")
    cap = record["rul_cap"]
    if cap is not None and (not isfinite(cap) or cap <= 0):
        raise ValueError("Invalid RUL cap.")
    capped = truth if cap is None else [min(t, cap) for t in truth]
    above = 0 if cap is None else sum(t > cap for t in truth)
    if record["mode"] == "single":
        values = [r["rul"] for r in rows]
        if not all(map(isfinite, values)):
            raise ValueError("Invalid single PHT prediction.")
        return dict(
            mode="single",
            fit_id=record["fit_id"],
            seed=record["seed"],
            engine_count=len(rows),
            rul_cap=cap,
            labels_above_cap=above,
            primary_capped_rmse=rmse(values, capped),
            secondary_raw_rmse=rmse(values, truth),
        )
    seeds = record["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid ensemble seeds or RUL cap.")
    means = []
    for row in rows:
        values = row["member_rul"]
        if len(values) != len(seeds) or not all(map(isfinite, values)):
            raise ValueError("Incomplete or invalid per-member predictions.")
        mean = fmean(values)
        if not isclose(mean, row["mean_rul"], abs_tol=1e-12, rel_tol=1e-13):
            raise ValueError(
                "Reported ensemble prediction differs from per-member mean."
            )
        means.append(mean)
    per_seed = []
    for i, seed in enumerate(seeds):
        guesses = [row["member_rul"][i] for row in rows]
        per_seed.append(
            {
                "seed": seed,
                "capped_rmse": rmse(guesses, capped),
                "raw_rmse": rmse(guesses, truth),
            }
        )
    return {
        "mode": record["mode"],
        "fit_id": record["fit_id"],
        "engine_count": len(rows),
        "ensemble_size": len(seeds),
        "rul_cap": cap,
        "labels_above_cap": above,
        "primary_capped_rmse": rmse(means, capped),
        "secondary_raw_rmse": rmse(means, truth),
        "per_seed": per_seed,
        "mean_individual_capped_rmse": fmean(x["capped_rmse"] for x in per_seed),
        "mean_individual_raw_rmse": fmean(x["raw_rmse"] for x in per_seed),
    }


def score_file(predictions_file, labels_file, output_file):
    predictions_file, labels_file, output_file = map(
        Path, (predictions_file, labels_file, output_file)
    )
    if output_file.resolve() in {predictions_file.resolve(), labels_file.resolve()}:
        raise ValueError("Choose a score output different from the inputs.")
    data = json.loads(predictions_file.read_text())
    subset = data.get("subset", "FD001")
    select_subset(labels_file, subset)
    truth = [float(t) for t in labels_file.read_text(encoding="ascii").split()]
    result = score_predictions(data, truth)
    if "subset" in data:
        result.update(subset=subset, inference_device=data["inference_device"])
    write_json(output_file, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = score_file(a.predictions, a.labels, a.output)
    print(
        f"Primary RMSE (RUL cap {cap_label(result['rul_cap'])}): {result['primary_capped_rmse']:.6f}"
    )
    print(f"Raw-label RMSE: {result['secondary_raw_rmse']:.6f}")
