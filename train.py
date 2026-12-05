"""Train one F/G/H Physical Health Timestep model from completed C-MAPSS histories."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    for key in ("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "DNNL_PRIMITIVE_CACHE_CAPACITY"):
        os.environ.setdefault(key, "32")

import torch
from filelock import FileLock

from checkpoints import SINGLE_FORMAT, load_model, write_weights
from cmapss import SUBSETS, feature_schema, select_subset
from devices import device_info, resolve_device
from fd001 import completed_training_runs
from pht import fit_single_prepared, prepare_units, reference_units
from pht_config import (
    DEFAULT_CONFIG,
    DEFAULT_SEED,
    FitConfig,
    add_fit_arguments,
    fit_overrides,
    validate_seed,
)
from storage import write_json


def fit_single_file(
    train_file,
    output,
    *,
    config=DEFAULT_CONFIG,
    seed=DEFAULT_SEED,
    subset=None,
    device="cpu",
):
    train_file, output = Path(train_file).resolve(), Path(output).resolve()
    subset = select_subset(train_file, subset)
    validate_seed(seed)
    device = resolve_device(device)
    manifest = dict(
        format=SINGLE_FORMAT,
        mode="single",
        config=asdict(config),
        seed=seed,
        features=list(feature_schema(subset)[0]),
        subset=subset,
        training=device_info(device),
        torch=str(torch.__version__),
        train_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
    )
    manifest["fit_id"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint, meta, anchor_file = (
        output / "single.pt",
        output / "fit.json",
        output / "training_anchors.json",
    )
    with FileLock(str(output / ".fit.lock")):
        if meta.exists() and json.loads(meta.read_text()) != manifest:
            raise ValueError(
                "The output directory belongs to another training configuration, dataset or device."
            )
        if checkpoint.exists():
            _, saved = load_model(checkpoint)
            if saved["fit_id"] != manifest["fit_id"]:
                raise ValueError("The saved single PHT belongs to another fit.")
            if (
                meta.exists()
                and anchor_file.exists()
                and json.loads(anchor_file.read_text())["fit_id"] == saved["fit_id"]
            ):
                return checkpoint
        torch.set_num_threads(1)
        runs = prepare_units(
            completed_training_runs(train_file, subset=subset), config, device
        )
        if (
            hashlib.sha256(train_file.read_bytes()).hexdigest()
            != manifest["train_sha256"]
        ):
            raise ValueError("The training file changed while preparing this run.")
        write_json(meta, manifest)
        model, anchors = fit_single_prepared(runs, config, seed)
        write_json(
            anchor_file,
            dict(
                fit_id=manifest["fit_id"],
                seed=seed,
                training_unit_ids=[u.unit_id for u in runs],
                reference_unit_ids=[
                    u.unit_id for u in reference_units(runs, config.reference_fraction)
                ],
                training_observations=sum(len(u.time) for u in runs),
                anchors=anchors.cpu().tolist(),
            ),
        )
        parameters = {
            name: value.cpu()
            for name, value in model.state_dict().items()
            if not name.startswith("reference_clock.")
        }
        write_weights(checkpoint, dict(manifest, parameters=parameters))
    return checkpoint


def fit_files(
    train_file,
    output,
    *,
    config=None,
    seed=None,
    seeds=None,
    modes=None,
    workers=1,
    subset=None,
    device="cpu",
):
    """Train a single PHT by default. Explicit legacy ensemble options delegate externally."""
    config = DEFAULT_CONFIG if config is None else config
    if seeds is not None or modes is not None:
        if seed is not None:
            raise ValueError("Use seeds for an ensemble or seed for a single PHT.")
        from ensemble import DEFAULT_SEEDS
        from train_ensemble import fit_ensemble_files

        return fit_ensemble_files(
            train_file,
            output,
            config=config,
            seeds=DEFAULT_SEEDS if seeds is None else seeds,
            modes=("member",) if modes is None else modes,
            workers=workers,
            subset=subset,
            device=device,
        )
    if workers != 1:
        raise ValueError("Single PHT training uses one worker.")
    return fit_single_file(
        train_file,
        output,
        config=config,
        seed=DEFAULT_SEED if seed is None else seed,
        subset=subset,
        device=device,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_file", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--subset", choices=SUBSETS)
    parser.add_argument("--seed", "--seed-start", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--members", type=int, help="Explicitly run an external ensemble"
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("member", "shared"),
        help="External ensemble modes",
    )
    add_fit_arguments(parser)
    a = parser.parse_args()
    config = FitConfig(**fit_overrides(a))
    if a.members is not None or a.modes is not None:
        from ensemble import DEFAULT_SEEDS

        n = len(DEFAULT_SEEDS) if a.members is None else a.members
        fit_files(
            a.train_file,
            a.output,
            config=config,
            seeds=range(a.seed, a.seed + n),
            modes=a.modes,
            workers=a.workers,
            subset=a.subset,
            device=a.device,
        )
    else:
        print(
            fit_files(
                a.train_file,
                a.output,
                config=config,
                seed=a.seed,
                workers=a.workers,
                subset=a.subset,
                device=a.device,
            )
        )


if __name__ == "__main__":
    main()
