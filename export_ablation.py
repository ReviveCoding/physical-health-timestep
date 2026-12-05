"""Export compact per-cycle evidence and verify the reported RUL metrics independently."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import ablation as study
from cmapss import SUBSETS
from predict_ablation import output_path
from storage import atomic_write, write_json


def digest(path):
    with path.open("rb") as file:
        checksum = hashlib.sha256()
        for block in iter(lambda: file.read(1 << 20), b""):
            checksum.update(block)
        return checksum.hexdigest()


def export_subset(data, work, results, subset):
    arms = study.conditions()
    names = [study.arm_name(*a) for a in arms]
    verified = json.loads((results / "verification.json").read_text())
    if verified["scope"] != "all_cycles" or subset not in verified["subsets"]:
        raise ValueError("Expected completed all-cycle scoring for this subset.")
    config = json.loads((work / "protocol.json").read_text())
    backend = config["backend"]["device"]
    evidence = []
    endpoint_members = []
    hashes = {}
    ids = lengths = None
    for arm in arms:
        path = output_path(work, subset, arm, "all_cycles")
        hashes[str(path.relative_to(work))] = digest(path)
        with np.load(path, allow_pickle=False) as record:
            if (
                str(record["arm"]) != study.arm_name(*arm)
                or tuple(record["seeds"]) != study.DEFAULT_SEEDS
            ):
                raise ValueError(f"Incompatible forecast file {path}.")
            if ids is None:
                ids, lengths = record["engine_ids"], record["lengths"]
            elif not (
                np.array_equal(ids, record["engine_ids"])
                and np.array_equal(lengths, record["lengths"])
            ):
                raise ValueError("Inconsistent engine observations.")
            values = record["forecasts"]
            evidence.append(values.mean(axis=1, dtype=np.float64))
            endpoint_members.append(values[lengths.cumsum() - 1])
    means = np.stack(evidence, axis=1)
    members = np.stack(endpoint_members, axis=1)
    raw = np.loadtxt(study.checked_data(data, subset, "RUL"), ndmin=1)
    final = means[lengths.cumsum() - 1]
    np.testing.assert_array_equal(members.mean(axis=2, dtype=np.float64), final)
    metrics = {}
    with (results / "rmse.csv").open(newline="", encoding="utf-8") as table:
        for r in csv.DictReader(table):
            if r["subset"] == subset:
                metrics[r["arm"], r["scope"]] = r
    if len(metrics) != 3 * len(arms):
        raise ValueError("Missing score rows.")
    split_at = lengths.cumsum()[:-1]
    unit_preds = np.split(means, split_at)
    max_error = 0.0
    for cap in ("120", "125", "raw"):
        cutoff = np.inf if cap == "raw" else int(cap)
        end_rmse = np.sqrt(
            np.mean((final - np.minimum(raw, cutoff)[:, None]) ** 2, axis=0)
        )
        per_unit_sse = []
        for prediction, last in zip(unit_preds, raw, strict=True):
            labels = np.minimum(last + np.arange(len(prediction) - 1, -1, -1), cutoff)
            per_unit_sse.append(np.sum(np.square(prediction - labels[:, None]), axis=0))
        sse = np.array(per_unit_sse)
        all_unit = np.sqrt(np.mean(sse / lengths[:, None], axis=0))
        all_cycle = np.sqrt(np.sum(sse, axis=0) / sum(lengths))
        for scope, scores in (
            ("endpoint", end_rmse),
            ("all_cycles_equal_engine", all_unit),
            ("all_cycles_pooled", all_cycle),
        ):
            logged = np.array(
                [float(metrics[name, scope][f"RMSE_eval_{cap}"]) for name in names]
            )
            max_error = max(max_error, float(np.abs(scores - logged).max()))
    if max_error > 1.0e-9:
        raise ValueError(f"Independent RMSE reproduction failed: {max_error}")
    weight_hashes = {}
    reused = study.use_published(work, backend)
    for arm in arms:
        if reused and arm == ("pht", "120", "120"):
            continue
        for seed in study.DEFAULT_SEEDS:
            path = study.member_file(work, subset, *arm, seed)
            weight_hashes[str(path.relative_to(work))] = digest(path)
    for cap in ("raw", "125") if reused else study.CAPS:
        for seed in study.DEFAULT_SEEDS:
            path = study.clock_file(work, subset, cap, seed)
            weight_hashes[str(path.relative_to(work))] = digest(path)
    if reused:
        for name in ("training_anchors.json", "member.pt"):
            file = study.released_file(subset, name)
            weight_hashes[str(file.relative_to(study.ROOT))] = digest(file)
    atomic_write(
        results / "forecasts.npz",
        lambda f: np.savez_compressed(
            f,
            subset=subset,
            arms=names,
            seeds=study.DEFAULT_SEEDS,
            engine_ids=ids,
            lengths=lengths,
            official_endpoint_RUL=raw,
            all_cycle_ensemble_mean=means,
            endpoint_members=members,
        ),
    )
    write_json(
        results / "evidence.json",
        dict(
            subset=subset,
            training=config,
            checkpoints=weight_hashes,
            forecast_files=hashes,
            compact_forecast_sha256=digest(results / "forecasts.npz"),
            independent_max_abs_rmse_error=max_error,
            verified_scalar_RMSEs=len(arms) * 3 * 3,
            per_seed_endpoint_forecasts=int(members.size),
            per_seed_all_cycle_forecasts=int(means.size * len(study.DEFAULT_SEEDS)),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("subset", choices=SUBSETS)
    args = parser.parse_args()
    export_subset(args.data, args.work, args.results, args.subset)
