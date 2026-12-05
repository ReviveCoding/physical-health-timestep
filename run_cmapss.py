"""Fit, predict and score independent PHT ensembles on NASA C-MAPSS subsets."""

import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    for key in ("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "DNNL_PRIMITIVE_CACHE_CAPACITY"):
        os.environ.setdefault(key, "32")

from cmapss import PAPER_RUL_CAP, SUBSETS
from devices import resolve_device
from pht import DEFAULT_CONFIG, MODES, FitConfig, validate_ensemble_options
from predict import predict_file
from score import score_file
from train import fit_files


def run_subset(
    data,
    output,
    subset,
    *,
    modes,
    device,
    workers,
    config,
    seeds,
    evaluate_only=False,
    results_root=None,
    replay_checks=None,
):
    observations = data / f"test_{subset}.txt"
    folder = output / subset
    results = (results_root or output) / subset
    seeds = tuple(seeds)
    checks = (
        dict(epochs=config.epochs, seeds=seeds)
        if replay_checks is None
        else replay_checks
    )
    if not evaluate_only:
        fit_files(
            data / f"train_{subset}.txt",
            folder,
            subset=subset,
            modes=modes,
            device=device,
            workers=workers,
            config=config,
            seeds=seeds,
        )
    for mode in modes:
        predict_file(
            folder / (mode + ".pt"),
            observations,
            results / f"predictions_{mode}.json",
            device=device,
            expected_rul_cap=config.rul_cap,
            expected_fit=dict(checks, mode=mode),
        )
    for mode in modes:
        scored = score_file(
            results / f"predictions_{mode}.json",
            data / f"RUL_{subset}.txt",
            results / f"scores_{mode}.json",
        )
        print(
            f"{subset} {mode} cap {scored['rul_cap']:g}: {scored['primary_capped_rmse']:.6f}"
            f" | raw: {scored['secondary_raw_rmse']:.6f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "data", type=Path, help="Directory containing the official text files"
    )
    p.add_argument("output", type=Path, help="One subdirectory per dataset")
    p.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS[1:]))
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument(
        "--workers", type=int, default=1, help="CPU processes; use 1 for CUDA"
    )
    p.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    p.add_argument(
        "--epochs",
        type=int,
        help="Training epochs (default 360), or an explicit replay check",
    )
    p.add_argument(
        "--seed-start",
        type=int,
        help="First training seed (default 7), or an explicit replay check",
    )
    p.add_argument(
        "--members",
        type=int,
        help="Ensemble size (default 30), or an explicit replay check",
    )
    p.add_argument(
        "--evaluate-only", action="store_true", help="Load trained models from output"
    )
    p.add_argument(
        "--results-dir", type=Path, help="Separate directory for predictions and scores"
    )
    p.add_argument(
        "--rul-cap",
        type=float,
        default=PAPER_RUL_CAP,
        help="Common max RUL. Default is the literature-comparison value of 120.",
    )
    args = p.parse_args()
    device = resolve_device(args.device)
    first = 7 if args.seed_start is None else args.seed_start
    count = 30 if args.members is None else args.members
    seeds = tuple(range(first, first + count))
    replay_checks = None
    if args.evaluate_only:
        replay_checks = {
            k: getattr(args, k)
            for k in ("epochs", "seed_start", "members")
            if getattr(args, k) is not None
        }
        if args.seed_start is not None and args.members is not None:
            replay_checks["seeds"] = seeds
    modes = tuple(dict.fromkeys(args.modes))
    for mode in modes:
        validate_ensemble_options(mode, seeds)
    config = FitConfig(
        epochs=DEFAULT_CONFIG.epochs if args.epochs is None else args.epochs,
        rul_cap=args.rul_cap,
    )
    for subset in dict.fromkeys(args.subsets):
        run_subset(
            args.data,
            args.output,
            subset,
            modes=modes,
            device=device,
            workers=args.workers,
            config=config,
            seeds=seeds,
            evaluate_only=args.evaluate_only,
            replay_checks=replay_checks,
            results_root=args.results_dir
            or (args.output / "replay" if args.evaluate_only else args.output),
        )


if __name__ == "__main__":
    main()
