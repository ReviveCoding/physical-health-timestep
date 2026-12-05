"""Score complete blinded forecasts and paired engine-bootstrap confidence intervals."""

import argparse
import csv
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import ablation as study
from cmapss import SUBSETS
from predict_ablation import output_path
from storage import atomic_write, write_json


def write_csv(path, rows):
    if not rows:
        raise ValueError("Empty result table.")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, lambda target: target.write(stream.getvalue().encode("utf-8")))


def read_forecasts(root, subset, arm, scope, protocol, file_hash, lengths):
    path = output_path(root, subset, arm, scope)
    with np.load(path, allow_pickle=False) as z:
        expected = (
            study.PROTOCOL,
            subset,
            study.arm_name(*arm),
            scope,
            protocol["backend"]["device"],
            file_hash,
        )
        actual = tuple(
            str(z[key])
            for key in ("protocol", "subset", "arm", "scope", "backend", "test_sha256")
        )
        if actual != expected or tuple(z["seeds"]) != study.DEFAULT_SEEDS:
            raise ValueError(f"Forecast metadata mismatch in {path}.")
        if not np.array_equal(
            z["engine_ids"], np.arange(1, len(lengths) + 1)
        ) or not np.array_equal(z["lengths"], lengths):
            raise ValueError(f"Test engine IDs or lengths differ in {path}.")
        forecasts = z["forecasts"]
    rows = int(lengths.sum()) if scope == "all_cycles" else len(lengths)
    if (
        forecasts.shape != (rows, len(study.DEFAULT_SEEDS))
        or not np.isfinite(forecasts).all()
    ):
        raise ValueError(f"Incomplete forecasts in {path}.")
    return forecasts


def scope_metrics(loss, lengths, counts, scope):
    if scope == "endpoint":
        by_engine, sizes = loss, np.ones(len(lengths), dtype=np.float64)
    else:
        starts = np.r_[0, np.cumsum(lengths)[:-1]]
        by_engine = np.add.reduceat(loss, starts, axis=0)
        sizes = lengths.astype(np.float64)
        if scope == "all_cycles_equal_engine":
            by_engine = by_engine / sizes[:, None]
            sizes = np.ones_like(sizes)
    score = np.sqrt(by_engine.sum(axis=0) / sizes.sum())
    draws = np.sqrt((counts @ by_engine) / (counts @ sizes)[:, None])
    return score, draws


def ranked_contrasts(arms):
    names = [study.arm_name(*arm) for arm in arms]
    pairs = list(combinations(range(len(names)), 2))
    # Report method minus comparator: PHT minus LT and sensors, LT minus sensors.
    return [(j, i) for i, j in pairs]


def summarize(data, output, results, subsets, scope, replicates=10000, seed=20261204):
    protocol = json.loads((output / "protocol.json").read_text())
    arms = study.conditions()
    if (
        protocol["protocol"] != study.PROTOCOL
        or protocol["conditions"] != list(map(list, arms))
        or protocol["seeds"] != list(study.DEFAULT_SEEDS)
    ):
        raise ValueError("Incomplete training protocol.")
    names = [study.arm_name(*a) for a in arms]
    metrics, comparisons, endpoints, subgroups, interactions, proof = (
        [],
        [],
        [],
        [],
        [],
        {},
    )
    for subset in subsets:
        test = study.checked_data(data, subset, "test")
        file_hash = hashlib.sha256(test.read_bytes()).hexdigest()
        obs = np.loadtxt(test, usecols=(0, 1), dtype=np.int32)
        ids, lengths = np.unique(obs[:, 0], return_counts=True)
        if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
            raise ValueError("Non-contiguous official test engine IDs.")
        if not np.array_equal(
            obs[:, 1], np.concatenate([np.arange(1, n + 1) for n in lengths])
        ):
            raise ValueError(
                "Official observation cycles differ from the forecast grid."
            )
        ends = np.cumsum(lengths) - 1
        pred = []
        published_error = None
        for arm in arms:
            forecasts = read_forecasts(
                output, subset, arm, scope, protocol, file_hash, lengths
            )
            if protocol["backend"]["device"] == "cpu" and arm == ("pht", "120", "120"):
                ref = json.loads(
                    study.released_file(subset, "predictions_member.json").read_text()
                )
                released = np.array(
                    [r["member_rul"] for r in ref["engines"]], dtype=np.float32
                )
                fresh = forecasts[ends] if scope == "all_cycles" else forecasts
                published_error = float(np.abs(fresh - released).max())
                if not protocol.get("refit_published", False) and not np.allclose(
                    fresh, released, rtol=1e-6, atol=1e-4
                ):
                    raise ValueError(
                        f"Released reference replay failed in {subset}: {published_error}"
                    )
            pred.append(np.mean(forecasts, axis=1, dtype=np.float64))
        pred = np.stack(pred, axis=1)
        endpoint_pred = pred[ends] if scope == "all_cycles" else pred
        # The official truth file is first read here, after loading all 13 blind forecasts.
        raw = np.loadtxt(study.checked_data(data, subset, "RUL"), ndmin=1)
        if len(raw) != len(ids) or not np.isfinite(raw).all():
            raise ValueError("Unexpected official endpoint truth.")
        if scope == "all_cycles":
            earlier = np.repeat(raw + lengths, lengths) - obs[:, 1]
            if not np.array_equal(earlier[ends], raw):
                raise ValueError(
                    "Prefix truth is not anchored to the official endpoint."
                )
        for i, engine in enumerate(ids):
            row = dict(
                subset=subset,
                engine_id=int(engine),
                last_cycle=int(lengths[i]),
                raw_RUL=raw[i],
            )
            row.update(zip(names, endpoint_pred[i], strict=True))
            endpoints.append(row)
        per_arm = {}
        for idx, (feature, f_cap, h_cap) in enumerate(arms):
            for band, mask in (
                ("0-120", raw <= 120),
                ("121-125", (raw > 120) & (raw <= 125)),
                ("above_125", raw > 125),
            ):
                if mask.any():
                    error = endpoint_pred[mask, idx] - raw[mask]
                    subgroups.append(
                        dict(
                            subset=subset,
                            arm=names[idx],
                            raw_RUL_group=band,
                            engines=int(mask.sum()),
                            raw_RMSE=float(np.sqrt(np.mean(error**2))),
                            mean_predicted_minus_true=float(np.mean(error)),
                        )
                    )
            per_arm[idx] = dict(
                subset=subset,
                arm=names[idx],
                feature=feature,
                PHT_train_RUL=f_cap or "",
                final_train_RUL=h_cap,
                seeds=len(study.DEFAULT_SEEDS),
                epochs=study.CONFIG.epochs,
                test_engines=len(ids),
                set="additional" if idx >= 11 else "core",
            )
        rng = np.random.default_rng(seed)
        # One resampling distribution for all arms and label policies in a dataset.
        counts = rng.multinomial(
            len(ids), np.full(len(ids), 1 / len(ids)), size=replicates
        ).astype(np.float64)
        report_scopes = (
            ["endpoint"]
            if scope == "endpoints"
            else ["endpoint", "all_cycles_equal_engine", "all_cycles_pooled"]
        )
        pairs = ranked_contrasts(arms)
        for metric_scope in report_scopes:
            rows = [dict(per_arm[j], scope=metric_scope) for j in range(len(arms))]
            for c in ("120", "125", "raw"):
                truth = raw if metric_scope == "endpoint" else earlier
                y = truth if c == "raw" else np.minimum(truth, int(c))
                forecasts = endpoint_pred if metric_scope == "endpoint" else pred
                point, boot = scope_metrics(
                    (forecasts - y[:, None]) ** 2, lengths, counts, metric_scope
                )
                for j, row in enumerate(rows):
                    row[f"RMSE_eval_{c}"] = point[j]
                for a, b in pairs:
                    delta = boot[:, a] - boot[:, b]
                    lo, hi = np.quantile(delta, [0.025, 0.975])
                    comparisons.append(
                        dict(
                            subset=subset,
                            scope=metric_scope,
                            eval_RUL=c,
                            method=names[a],
                            comparator=names[b],
                            RMSE_difference=point[a] - point[b],
                            CI95_low=lo,
                            CI95_high=hi,
                        )
                    )
                for threshold in ("120", "125"):
                    both = names.index(study.arm_name("pht", threshold, threshold))
                    only_h = names.index(study.arm_name("pht", "raw", threshold))
                    only_f = names.index(study.arm_name("pht", threshold, "raw"))
                    neither = names.index(study.arm_name("pht", "raw", "raw"))
                    delta = (
                        boot[:, both]
                        - boot[:, only_h]
                        - boot[:, only_f]
                        + boot[:, neither]
                    )
                    lo, hi = np.quantile(delta, [0.025, 0.975])
                    interactions.append(
                        dict(
                            subset=subset,
                            scope=metric_scope,
                            train_cap=threshold,
                            eval_RUL=c,
                            interaction=point[both]
                            - point[only_h]
                            - point[only_f]
                            + point[neither],
                            CI95_low=lo,
                            CI95_high=hi,
                        )
                    )
            metrics.extend(rows)
        proof[subset] = dict(
            engines=len(ids),
            observations=int(lengths.sum()),
            members_per_condition=len(study.DEFAULT_SEEDS),
            new_conditions=12
            if study.use_published(output, protocol["backend"]["device"])
            else 13,
            core_conditions=11,
            additional_conditions=2,
            eval_caps=[120, 125, "raw"],
            max_abs_released_member_replay_error=published_error,
        )
    write_csv(results / "rmse.csv", metrics)
    write_csv(results / "paired_differences.csv", comparisons)
    write_csv(results / "endpoint_predictions.csv", endpoints)
    write_csv(results / "endpoint_subgroups.csv", subgroups)
    write_csv(results / "cap_interactions.csv", interactions)
    write_json(
        results / "verification.json",
        dict(
            scope=scope,
            bootstrap_resamples=replicates,
            bootstrap_seed=seed,
            units_of_resampling="engines, paired across conditions",
            metric_units="cycles",
            prediction_clipping=False,
            subsets=proof,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    p.add_argument("--scope", choices=("endpoints", "all_cycles"), default="endpoints")
    args = p.parse_args()
    summarize(args.data, args.output, args.results, args.subsets, args.scope)
