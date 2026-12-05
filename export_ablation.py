"""Export compact per-cycle evidence and verify the reported RUL metrics independently."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

import ablation as study
from cmapss import SUBSETS
from devices import resolve_device
from fd001 import read_histories
from predict_ablation import forecast, output_path, regressor
from score_ablation import model_set_digest, read_forecasts
from score_tables import locked_results
from storage import atomic_write, write_json


def digest(path):
    with path.open("rb") as file:
        checksum = hashlib.sha256()
        for block in iter(lambda: file.read(1 << 20), b""):
            checksum.update(block)
        return checksum.hexdigest()


def replay_prefixes(
    histories, lengths, forecasts, work, subset, arm, backend, inference_device="cpu"
):
    device = resolve_device(inference_device)
    order = np.argsort(lengths, kind="stable")
    sample = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    errors = []
    feature, f_cap, _ = arm
    settings = study.read_settings(work)
    for column in dict.fromkeys((0, len(settings.seeds) - 1)):
        seed = settings.seeds[column]
        head = regressor(
            study.load_member(work, subset, *arm, seed, backend),
            device,
            settings.config,
        )
        clock = None
        if feature == "pht":
            _, state = study.get_clock(work, subset, f_cap, seed, backend)
            clock = regressor(state, device, settings.config)
        for pos in sample:
            time, sensors = histories[pos]
            cutoffs = sorted(
                {1, max(1, len(time) // 2), max(1, len(time) - 1), len(time)}
            )
            for cutoff in cutoffs:
                local = forecast(
                    time[:cutoff].to(device),
                    sensors[:cutoff].to(device),
                    feature,
                    clock,
                    head,
                    False,
                ).item()
                stored = float(forecasts[offsets[pos] + cutoff - 1, column])
                if not np.isclose(local, stored, atol=2.0e-3, rtol=5.0e-5):
                    raise ValueError(
                        f"{subset} {arm} seed={seed} cutoff={cutoff}: {local} vs {stored}"
                    )
                errors.append(abs(local - stored))
    return errors


def export_subset(data, work, results, subset):
    with FileLock(str(work / ".predict-all_cycles.lock")), locked_results(results):
        return _export_subset(data, work, results, subset)


def _export_subset(data, work, results, subset):
    settings = study.read_settings(work)
    arms = study.conditions(settings.caps)
    names = [study.arm_name(*a) for a in arms]
    verified = json.loads((results / "verification.json").read_text())
    status = verified["subsets"].get(subset, {})
    if not status or status.get("scope", verified["scope"]) != "all_cycles":
        raise ValueError("Expected completed all-cycle scoring for this subset.")
    config = json.loads((work / "protocol.json").read_text())
    backend = config["backend"]["device"]
    evidence = []
    endpoint_members = []
    hashes = {}
    torch.set_num_threads(1)
    test_file = study.checked_data(data, subset, "test")
    file_hash = digest(test_file)
    observed = read_histories(test_file, subset=subset)
    ids = np.asarray(list(observed), dtype=np.int32)
    histories = list(observed.values())
    lengths = np.array([len(t) for t, _ in histories], dtype=np.int32)
    causal_replay_errors = []
    weights = {}
    runtimes = set()
    for arm in arms:
        path = output_path(work, subset, arm, "all_cycles")
        hashes[str(path.relative_to(work))] = digest(path)
        values, runtime, weight_hash = read_forecasts(
            work, subset, arm, "all_cycles", config, file_hash, lengths
        )
        weights[study.arm_name(*arm)] = weight_hash
        runtimes.add(runtime)
        causal_replay_errors.extend(
            replay_prefixes(
                histories,
                lengths,
                values,
                work,
                subset,
                arm,
                backend,
                json.loads(runtime)["device"],
            )
        )
        evidence.append(values.mean(axis=1, dtype=np.float64))
        endpoint_members.append(values[lengths.cumsum() - 1])
    if len(runtimes) != 1 or (
        "forecast_model_set" in status
        and model_set_digest(file_hash, runtime, weights)
        != status["forecast_model_set"]
    ):
        raise ValueError(
            f"{subset} forecasts differ from the scored models or inference runtime."
        )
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
    for cap in (*settings.caps[1:], "raw"):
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
        for seed in settings.seeds:
            path = study.member_file(work, subset, *arm, seed)
            weight_hashes[str(path.relative_to(work))] = digest(path)
    for cap in settings.caps:
        if reused and cap == "120":
            continue
        for seed in settings.seeds:
            path = study.clock_file(work, subset, cap, seed)
            weight_hashes[str(path.relative_to(work))] = digest(path)
    if reused:
        for name in ("training_anchors.json", "member.pt"):
            file = study.released_file(subset, name)
            weight_hashes[str(file.relative_to(study.ROOT))] = digest(file)
    evidence_dir = results / subset if len(verified["subsets"]) > 1 else results
    atomic_write(
        evidence_dir / "forecasts.npz",
        lambda f: np.savez_compressed(
            f,
            subset=subset,
            arms=names,
            seeds=settings.seeds,
            engine_ids=ids,
            lengths=lengths,
            official_endpoint_RUL=raw,
            all_cycle_ensemble_mean=means,
            endpoint_members=members,
        ),
    )
    write_json(
        evidence_dir / "evidence.json",
        dict(
            subset=subset,
            training=config,
            checkpoints=weight_hashes,
            forecast_files=hashes,
            compact_forecast_sha256=digest(evidence_dir / "forecasts.npz"),
            independent_max_abs_rmse_error=max_error,
            verified_scalar_RMSEs=len(arms) * 3 * 3,
            direct_prefix_checks=len(causal_replay_errors),
            prefix_replay_device=json.loads(runtime)["device"],
            max_abs_direct_prefix_error=max(causal_replay_errors),
            per_seed_endpoint_forecasts=int(members.size),
            per_seed_all_cycle_forecasts=int(means.size * len(settings.seeds)),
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
