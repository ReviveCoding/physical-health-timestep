"""Score complete blinded forecasts and paired engine-bootstrap confidence intervals."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from filelock import FileLock

import ablation as study
from cmapss import SUBSETS
from predict_ablation import (
    CACHE_ERRORS,
    forecast_metadata,
    model_states,
    output_path,
    read_cached,
)
from score_tables import publish_scores


def read_forecasts(root, subset, arm, scope, protocol, file_hash, lengths):
    backend = protocol["backend"]["device"]
    _, weights = model_states(root, subset, arm, backend)
    expected = forecast_metadata(subset, arm, scope, backend, file_hash, weights)
    path = output_path(root, subset, arm, scope)
    try:
        values, runtime = read_cached(
            path,
            expected,
            np.arange(1, len(lengths) + 1),
            lengths,
            study.StudySettings.from_record(protocol).seeds,
        )
    except CACHE_ERRORS as exc:
        raise ValueError(
            f"Missing, stale or unverified forecast {path}. Run predict_ablation.py for {subset} with --scope {scope}."
        ) from exc
    return values, runtime, weights


def model_set_digest(test_hash, runtime, weights):
    return hashlib.sha256(
        json.dumps([test_hash, runtime, weights], sort_keys=True).encode()
    ).hexdigest()


def check_released_endpoints(subset, fresh, inference_device, refit):
    ref = json.loads(study.released_file(subset, "predictions_member.json").read_text())
    published = np.array([r["member_rul"] for r in ref["engines"]], dtype=np.float32)
    if fresh.shape != published.shape:
        raise ValueError(f"{subset} released endpoint or member grid differs.")
    maximum = float(np.abs(fresh - published).max())
    reference_device = ref.get("inference_device", "cpu")
    strict = not refit and reference_device == inference_device
    if strict and not np.allclose(fresh, published, rtol=1e-6, atol=1e-4):
        raise ValueError(f"Released reference replay failed in {subset}: {maximum}")
    return maximum, {"device": reference_device, "same_device_weight_replay": strict}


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
    with FileLock(str(output / f".predict-{scope}.lock")):
        return _summarize(
            data,
            output,
            results,
            tuple(dict.fromkeys(subsets)),
            scope,
            replicates,
            seed,
        )


def _summarize(data, output, results, subsets, scope, replicates, seed):
    protocol = json.loads((output / "protocol.json").read_text())
    settings = study.StudySettings.from_record(protocol)
    arms = study.conditions(settings.caps)
    low, high = sorted(map(int, settings.caps[1:]))
    eval_caps = (*settings.caps[1:], "raw")
    if (
        protocol["protocol"] != study.PROTOCOL
        or protocol["conditions"] != list(map(list, arms))
        or protocol["seeds"] != list(settings.seeds)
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
        runtimes = set()
        weight_hashes = {}
        published_error = reference_check = None
        for arm in arms:
            forecasts, runtime, weights = read_forecasts(
                output, subset, arm, scope, protocol, file_hash, lengths
            )
            runtimes.add(runtime)
            if len(runtimes) != 1:
                raise ValueError(
                    f"{subset} uses mixed inference devices or runtimes. Re-run predict_ablation.py with one --device."
                )
            weight_hashes[study.arm_name(*arm)] = weights
            if (
                settings.matches_published
                and protocol["backend"]["device"] == "cpu"
                and arm == ("pht", "120", "120")
            ):
                fresh = forecasts[ends] if scope == "all_cycles" else forecasts
                published_error, reference_check = check_released_endpoints(
                    subset,
                    fresh,
                    json.loads(runtime)["device"],
                    protocol.get("refit_published", False),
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
                (f"0-{low}", raw <= low),
                (f"{low + 1}-{high}", (raw > low) & (raw <= high)),
                (f"above_{high}", raw > high),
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
                seeds=len(settings.seeds),
                epochs=settings.config.epochs,
                test_engines=len(ids),
                set="additional" if idx >= 11 else "core",
            )
            if any(
                getattr(settings.config, f"epochs_{stage}") is not None
                for stage in "fgh"
            ):
                for stage in "fgh":
                    per_arm[idx][f"epochs_{stage}"] = (
                        settings.config.stage_epochs(stage)
                        if stage == "h" or feature == "pht"
                        else ""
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
            for c in eval_caps:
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
                for threshold in settings.caps[1:]:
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
            scope=scope,
            inference=json.loads(runtime),
            forecast_model_set=model_set_digest(file_hash, runtime, weight_hashes),
            engines=len(ids),
            observations=int(lengths.sum()),
            members_per_condition=len(settings.seeds),
            new_conditions=12
            if study.use_published(output, protocol["backend"]["device"])
            else 13,
            core_conditions=11,
            additional_conditions=2,
            eval_caps=[*(int(c) for c in settings.caps[1:]), "raw"],
            max_abs_released_member_replay_error=published_error,
            released_reference_check=reference_check,
        )
    publish_scores(
        results,
        {
            "rmse.csv": metrics,
            "paired_differences.csv": comparisons,
            "endpoint_predictions.csv": endpoints,
            "endpoint_subgroups.csv": subgroups,
            "cap_interactions.csv": interactions,
        },
        dict(
            bootstrap_resamples=replicates,
            bootstrap_seed=seed,
            units_of_resampling="engines, paired across conditions",
            metric_units="cycles",
            prediction_clipping=False,
            study_parameters=dict(
                architecture=study.asdict(settings.config),
                seeds=list(settings.seeds),
                caps=list(settings.caps),
            ),
        ),
        proof,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    p.add_argument("--scope", choices=("endpoints", "all_cycles"), default="endpoints")
    p.add_argument("--bootstrap-resamples", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=20261204)
    args = p.parse_args()
    if args.bootstrap_resamples < 1 or args.bootstrap_seed < 0:
        p.error("Use a positive bootstrap count and a nonnegative seed.")
    summarize(
        args.data,
        args.output,
        args.results,
        args.subsets,
        args.scope,
        args.bootstrap_resamples,
        args.bootstrap_seed,
    )
