"""Audit the published run against NASA file hashes, training maps and saved forecasts."""

import argparse
import hashlib
import json
import math
import random
import struct
from collections import Counter
from pathlib import Path
from statistics import fmean, quantiles

from cmapss import PAPER_RUL_CAP, SUBSETS, feature_schema
from storage import write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paired_interval(member, shared, truth):
    base_sq = [(p - y) ** 2 for p, y in zip(member, truth, strict=True)]
    other_sq = [(p - y) ** 2 for p, y in zip(shared, truth, strict=True)]
    rng = random.Random(20261204)
    n = len(truth)
    diff = []
    for _ in range(10000):
        idx = rng.choices(range(n), k=n)
        other = math.sqrt(sum(other_sq[i] for i in idx) / n)
        base = math.sqrt(sum(base_sq[i] for i in idx) / n)
        diff.append(other - base)
    bounds = quantiles(diff, n=40, method="inclusive")
    return [bounds[0], bounds[-1]]


def verify_subset(subset, data, run, manifest):
    def official(kind):
        contents = (data / f"{kind}_{subset}.txt").read_bytes()
        require(
            hashlib.sha256(contents).hexdigest() == manifest[kind]["sha256"],
            f"{subset} differs from the official {kind} file.",
        )
        return contents

    def lengths(kind):
        counts = Counter(
            int(line.split(maxsplit=1)[0]) for line in official(kind).splitlines()
        )
        require(
            len(counts) == manifest[kind]["units"]
            and sum(counts.values()) == manifest[kind]["observations"],
            f"Unexpected {kind} counts for {subset}.",
        )
        return counts

    train, test = lengths("train"), lengths("test")
    fit = read_json(run / "fit.json")
    anchors = read_json(run / "training_anchors.json")
    cfg = fit["config"]
    seeds = list(range(7, 37))
    require(
        fit.get("subset", "FD001") == subset
        and fit["seeds"] == seeds
        and tuple(fit["features"]) == feature_schema(subset)[0]
        and fit["train_sha256"] == manifest["train"]["sha256"],
        f"Mismatch in the {subset} fit manifest.",
    )
    require(
        cfg["epochs"] == 360
        and cfg["rul_cap"] == PAPER_RUL_CAP
        and cfg["reference_fraction"] == 0.4
        and (
            cfg["batch_size"],
            cfg["hidden_size"],
            cfg["head_size"],
            cfg["dropout"],
            cfg["lr"],
        )
        == (16, 35, 50, 0.5, 0.003),
        "Unexpected training protocol.",
    )
    selected = sorted(train, key=lambda i: (-train[i], str(i)))[
        : int(len(train) * cfg["reference_fraction"])
    ]
    require(
        anchors["reference_unit_ids"] == list(map(str, selected))
        and anchors["training_unit_ids"] == list(map(str, sorted(train)))
        and anchors["fit_id"] == fit["fit_id"]
        and anchors["seed_order"] == seeds
        and anchors["training_observations"] == sum(train.values()),
        f"Training engines or reference selection differ for {subset}.",
    )
    values = anchors["member_anchors"]
    require(
        len(values) == len(seeds) and all(len(row) == len(train) for row in values),
        "Invalid anchor matrix.",
    )
    common = [
        struct.unpack("<f", struct.pack("<f", fmean(col)))[0]
        for col in zip(*values, strict=True)
    ]
    require(
        common == anchors["shared_anchors"],
        "Shared PHT is not the mean of the training PHTs.",
    )

    records = {
        mode: read_json(run / f"predictions_{mode}.json")
        for mode in ("member", "shared")
    }
    # Both blind prediction records are loaded before the endpoint labels are opened.
    truth = list(map(float, official("RUL").split()))
    require(len(truth) == len(test), "Wrong number of official endpoint labels.")
    capped = [min(PAPER_RUL_CAP, t) for t in truth]
    checked = {}
    for mode, prediction in records.items():
        score = read_json(run / f"scores_{mode}.json")
        require(
            prediction["seeds"] == seeds
            and prediction["fit_id"] == fit["fit_id"]
            and prediction["mode"] == mode
            and prediction["rul_cap"] == PAPER_RUL_CAP
            and prediction["observation_scope"] == "file_endpoint"
            and prediction.get("subset", "FD001") == subset
            and hashlib.sha256((run / f"{mode}.pt").read_bytes()).hexdigest()
            == prediction["model_sha256"],
            f"Model/forecast provenance differs in {subset} {mode}.",
        )
        rows = prediction["engines"]
        require(
            [row["engine_id"] for row in rows] == list(range(1, len(test) + 1))
            and [row["last_observed_cycle"] for row in rows]
            == [test[i] for i in sorted(test)],
            "Forecast rows do not match official engine endpoints.",
        )
        for row in rows:
            for key in ("member_rul", "member_last_pht"):
                require(
                    len(row[key]) == len(seeds) and all(map(math.isfinite, row[key])),
                    "Invalid member output.",
                )
            require(
                row["mean_rul"] == fmean(row["member_rul"])
                and row["mean_last_pht"] == fmean(row["member_last_pht"]),
                "Reported ensemble mean differs from the member predictions.",
            )
        forecasts = [r["mean_rul"] for r in rows]

        def metric(target, pred=forecasts):
            return math.sqrt(
                math.fsum((a - b) ** 2 for a, b in zip(pred, target, strict=True))
                / len(target)
            )

        capped_result, raw_result = metric(capped), metric(truth)
        require(
            math.isclose(
                capped_result, score["primary_capped_rmse"], abs_tol=1e-12, rel_tol=0
            )
            and math.isclose(
                raw_result, score["secondary_raw_rmse"], abs_tol=1e-12, rel_tol=0
            )
            and score["labels_above_cap"] == sum(t > PAPER_RUL_CAP for t in truth),
            "Independent endpoint score verification failed.",
        )
        require(
            [r["seed"] for r in score["per_seed"]] == seeds,
            "Wrong sequence of member scores.",
        )
        for j, per_seed in enumerate(score["per_seed"]):
            pred = [r["member_rul"][j] for r in rows]
            for key, target in (("capped_rmse", capped), ("raw_rmse", truth)):
                require(
                    math.isclose(
                        metric(target, pred), per_seed[key], rel_tol=0, abs_tol=1e-12
                    ),
                    "Invalid per-seed RMSE.",
                )
        if subset == "FD001" and mode == "member":
            buffer = b"".join(
                struct.pack("<f", row["member_rul"][j])
                for j in range(len(seeds))
                for row in rows
            )
            require(
                hashlib.sha256(buffer).hexdigest()
                == "46256e2ed9a33419184fcba87df1595fdb74d3c9aebe7d665b3fba4db7cc6db5",
                "Previous FD001 baseline changed.",
            )
        checked[mode] = {
            "inference_device": prediction.get("inference_device", "cpu"),
            "member_forecasts": len(rows) * len(seeds),
            "capped_rmse": capped_result,
            "raw_rmse": raw_result,
        }
    members = [r["mean_rul"] for r in records["member"]["engines"]]
    shared = [r["mean_rul"] for r in records["shared"]["engines"]]
    interval = paired_interval(members, shared, capped)
    delta = checked["shared"]["capped_rmse"] - checked["member"]["capped_rmse"]
    return {
        "subset": subset,
        "training_device": fit.get("training", {"device": "cpu"})["device"],
        "train_engines": len(train),
        "test_engines": len(test),
        "train_observations": sum(train.values()),
        "test_observations": sum(test.values()),
        "reference_engines": len(selected),
        "features": len(fit["features"]),
        "cap": PAPER_RUL_CAP,
        "max_official_endpoint_rul": max(truth),
        "test_labels_above_cap": sum(t > PAPER_RUL_CAP for t in truth),
        "modes": checked,
        "shared_minus_member_capped_rmse": delta,
        "paired_engine_bootstrap_95pct_capped_delta": interval,
        "bootstrap_resamples": 10000,
        "bootstrap_seed": 20261204,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    fingerprints = read_json(Path(__file__).with_name("dataset_manifest.json"))
    report = {
        s: verify_subset(s, args.data, args.runs / s, fingerprints[s])
        for s in args.subsets
    }
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2))
