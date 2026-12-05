"""Train, predict and score one PHT per C-MAPSS subset, or explicitly select an ensemble."""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    for key in ("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "DNNL_PRIMITIVE_CACHE_CAPACITY"):
        os.environ.setdefault(key, "32")

from cmapss import SUBSETS
from devices import resolve_device
from pht_config import (
    DEFAULT_CONFIG,
    DEFAULT_SEED,
    FitConfig,
    add_fit_arguments,
    cap_label,
    fit_overrides,
    validate_seed,
)
from predict import predict_file
from score import score_file
from train import fit_files


def run_subset(
    data,
    output,
    subset,
    *,
    modes=None,
    device="cpu",
    workers=1,
    config=DEFAULT_CONFIG,
    seed=None,
    seeds=None,
    evaluate_only=False,
    results_root=None,
    replay_checks=None,
):
    data, output = Path(data), Path(output)
    folder = output / subset
    results = Path(results_root or output) / subset
    single = modes is None and seeds is None
    if single:
        seed = DEFAULT_SEED if seed is None else seed
        validate_seed(seed)
        modes = ("single",)
        checks = dict(asdict(config), seed_start=seed)
        options = dict(seed=seed)
    else:
        from ensemble import DEFAULT_SEEDS, validate_ensemble_options

        if seeds is None:
            first = DEFAULT_SEED if seed is None else seed
            seeds = range(first, first + len(DEFAULT_SEEDS))
        seeds = tuple(seeds)
        if seed is not None and seeds and seed != seeds[0]:
            raise ValueError("The ensemble first seed differs from the supplied seeds.")
        modes = tuple(dict.fromkeys(("member",) if modes is None else modes))
        if not modes:
            raise ValueError("Select an ensemble mode.")
        for mode in modes:
            validate_ensemble_options(mode, seeds)
        checks = dict(asdict(config), seeds=seeds)
        options = dict(modes=modes, seeds=seeds)
    if replay_checks is not None:
        checks = dict(replay_checks)
    if not evaluate_only:
        fit_files(
            data / f"train_{subset}.txt",
            folder,
            subset=subset,
            device=device,
            workers=workers,
            config=config,
            **options,
        )
    expected = {}
    if "rul_cap" in checks:
        expected["expected_rul_cap"] = checks.pop("rul_cap")
    for mode in modes:
        predict_file(
            folder / (mode + ".pt"),
            data / f"test_{subset}.txt",
            results / f"predictions_{mode}.json",
            device=device,
            expected_fit=dict(checks, mode=mode),
            **expected,
        )
    for mode in modes:
        scored = score_file(
            results / f"predictions_{mode}.json",
            data / f"RUL_{subset}.txt",
            results / f"scores_{mode}.json",
        )
        print(
            f"{subset} {mode} cap {cap_label(scored['rul_cap'])}: {scored['primary_capped_rmse']:.6f}"
            f" | raw: {scored['secondary_raw_rmse']:.6f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "data", type=Path, help="Directory containing official C-MAPSS files"
    )
    p.add_argument("output", type=Path, help="One subdirectory per dataset")
    p.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS[1:]))
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--seed",
        "--seed-start",
        dest="seed_start",
        type=int,
        help="Single seed or first ensemble seed (default 7)",
    )
    p.add_argument(
        "--ensemble",
        action="store_true",
        help="Run the external deep ensemble (default 30 members)",
    )
    p.add_argument(
        "--modes",
        choices=("member", "shared"),
        nargs="+",
        help="Opt into external ensemble modes",
    )
    p.add_argument(
        "--members", type=int, help="Opt into an external ensemble of this size"
    )
    p.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Load saved single or ensemble checkpoints",
    )
    p.add_argument("--results-dir", type=Path)
    add_fit_arguments(p)
    a = p.parse_args()
    device = resolve_device(a.device)
    overrides = fit_overrides(a)
    config = FitConfig(**overrides)
    seed = DEFAULT_SEED if a.seed_start is None else a.seed_start
    checks = dict(overrides)
    if a.seed_start is not None:
        checks["seed_start"] = seed
    if a.members is not None:
        checks["members"] = a.members
        if a.seed_start is not None:
            checks["seeds"] = tuple(range(seed, seed + a.members))
    for subset in dict.fromkeys(a.subsets):
        modes = a.modes
        if modes is None and (a.ensemble or a.members is not None):
            modes = ("member",)
        if (
            modes is None
            and a.evaluate_only
            and not (a.output / subset / "single.pt").exists()
        ):
            # Existing released runs contain explicit member/shared checkpoints.
            existing = [
                m
                for m in ("member", "shared")
                if (a.output / subset / (m + ".pt")).exists()
            ]
            modes = existing or None
        seeds = None
        if modes is not None:
            from ensemble import DEFAULT_SEEDS

            count = len(DEFAULT_SEEDS) if a.members is None else a.members
            seeds = range(seed, seed + count)
        run_subset(
            a.data,
            a.output,
            subset,
            modes=modes,
            seed=seed,
            seeds=seeds,
            device=device,
            workers=a.workers,
            config=config,
            evaluate_only=a.evaluate_only,
            replay_checks=checks if a.evaluate_only else None,
            results_root=a.results_dir
            or (a.output / "replay" if a.evaluate_only else a.output),
        )


if __name__ == "__main__":
    main()
