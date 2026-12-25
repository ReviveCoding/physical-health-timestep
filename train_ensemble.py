"""Fit the C-MAPSS PHT ensemble from completed training histories. Resume completed members."""

import argparse
import ctypes
import gc
import hashlib
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    for key in ("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "DNNL_PRIMITIVE_CACHE_CAPACITY"):
        os.environ.setdefault(key, "32")

import torch
from filelock import FileLock

from checkpoints import FORMAT, LEGACY_FORMAT, read_weights, write_weights
from cmapss import SUBSETS, feature_schema, select_subset
from devices import device_info, resolve_device
from ensemble import DEFAULT_SEEDS, MODES, mean_anchors, validate_ensemble_options
from fd001 import completed_training_runs
from pht import (
    fit_predictor,
    fit_reference,
    prepare_units,
    reference_units,
)
from pht_config import (
    DEFAULT_SEED,
    FitConfig,
    add_fit_arguments,
    cap_label,
    fit_overrides,
)
from storage import write_json

UNITS = CONFIG = CACHE = FIT_ID = None
try:
    TRIM = ctypes.CDLL(None).malloc_trim
except (AttributeError, OSError, TypeError):
    TRIM = None


def initialize(train_file, config, directory, fit_id, subset, device):
    global UNITS, CONFIG, CACHE, FIT_ID
    torch.set_num_threads(1)
    units = prepare_units(
        completed_training_runs(train_file, subset=subset), config, device
    )
    manifest = json.loads((directory / "fit.json").read_text())
    if (
        manifest["fit_id"] != fit_id
        or hashlib.sha256(Path(train_file).read_bytes()).hexdigest()
        != manifest["train_sha256"]
    ):
        raise ValueError("The training file changed while preparing this run.")
    UNITS = units
    CONFIG, CACHE, FIT_ID = config, directory / "cache", fit_id
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=config.lr)


def entry_path(cache, kind, seed):
    return cache / kind / f"seed_{seed:02d}.pt"


def read_entry(cache, kind, seed, fit_id):
    record = read_weights(entry_path(cache, kind, seed))
    if (record["fit_id"], record["kind"], record["seed"]) != (fit_id, kind, seed):
        raise ValueError(f"Incompatible cached {kind} for seed {seed}.")
    return record


def fit_job(job):
    kind, seed = job
    gc.collect()
    if TRIM is not None:
        TRIM(0)
    if kind == "reference":
        item = fit_reference(UNITS, CONFIG, seed)
    else:
        ref = read_entry(CACHE, "reference", seed, FIT_ID)
        anchors = ref["anchors"]
        if kind == "shared":
            shared = read_weights(CACHE / "mean_anchors.pt")
            if shared["fit_id"] != FIT_ID:
                raise ValueError("Shared PHT was derived from another run.")
            anchors = shared["anchors"]
        model = fit_predictor(UNITS, CONFIG, ref, anchors)
        item = {"parameters": model.cpu().state_dict()}
    item.update(kind=kind, seed=seed, fit_id=FIT_ID)
    write_weights(entry_path(CACHE, kind, seed), item)
    return kind, seed


def run_batch(jobs, workers, args):
    root = args[2]
    while True:
        todo = [
            (kind, seed)
            for kind, seed in jobs
            if not entry_path(root / "cache", kind, seed).exists()
        ]
        if not todo:
            return workers
        print(f"{len(todo)} pending fits, {workers} worker(s)", flush=True)
        if workers == 1:
            for job in todo:
                print(*fit_job(job), flush=True)
            return 1
        try:
            if (
                sys.platform.startswith("linux")
                and "fork" in multiprocessing.get_all_start_methods()
            ):
                pool = ProcessPoolExecutor(
                    max_workers=workers, mp_context=multiprocessing.get_context("fork")
                )
            else:
                pool = ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=initialize,
                    initargs=args,
                )
            with pool:
                for f in as_completed([pool.submit(fit_job, j) for j in todo]):
                    print(*f.result(), flush=True)
            return workers
        except BrokenProcessPool:
            workers -= 1
            print(
                f"Worker interrupted. Retrying unfinished fits with {workers} worker(s).",
                flush=True,
            )


def fit_ensemble_files(
    train_file,
    output,
    *,
    config=None,
    seeds=DEFAULT_SEEDS,
    modes=("member",),
    workers=1,
    subset=None,
    device="cpu",
):
    train_file, output = Path(train_file).resolve(), Path(output).resolve()
    subset = select_subset(train_file, subset)
    if config is None:
        config = FitConfig()
    device = resolve_device(device)
    if device.type == "cuda" and workers != 1:
        raise ValueError("Use one training worker for one selected CUDA device.")
    seeds, modes = tuple(seeds), tuple(dict.fromkeys(modes))
    if not modes or workers < 1:
        raise ValueError("Specify at least one mode and one worker.")
    for mode in modes:
        validate_ensemble_options(mode, seeds)
    manifest = {
        "format": FORMAT,
        "config": asdict(config),
        "seeds": list(seeds),
        "features": list(feature_schema(subset)[0]),
        "subset": subset,
        "training": device_info(device),
        "torch": str(torch.__version__),
        "train_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".fit.lock")):
        manifest_file = output / "fit.json"
        previous = (
            json.loads(manifest_file.read_text()) if manifest_file.exists() else None
        )
        if previous and FitConfig(**previous["config"]) == config:
            # Keep the identity of archived manifests that predate optional settings.
            manifest["config"] = previous["config"]
        if (
            previous
            and previous.get("format") == LEGACY_FORMAT
            and subset == "FD001"
            and device.type == "cpu"
        ):
            manifest["format"] = LEGACY_FORMAT
            del manifest["subset"], manifest["training"]
        fit_id = hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest()
        manifest["fit_id"] = fit_id
        if previous is not None and previous != manifest:
            raise ValueError(
                "The output directory belongs to another training configuration, dataset or device."
            )
        write_json(manifest_file, manifest)
        args = (train_file, config, output, fit_id, subset, device)
        print(
            f"{subset} on {device} ({len(seeds)} seeds, F/G/H epochs {config.stage_epochs('f')}/{config.stage_epochs('g')}/{config.stage_epochs('h')}, max RUL {cap_label(config.rul_cap)})",
            flush=True,
        )
        initialize(*args)
        workers = run_batch([("reference", s) for s in seeds], workers, args)
        cache = output / "cache"
        refs = [read_entry(cache, "reference", s, fit_id) for s in seeds]
        common = mean_anchors(refs)
        write_weights(cache / "mean_anchors.pt", {"anchors": common, "fit_id": fit_id})
        write_json(
            output / "training_anchors.json",
            {
                "fit_id": fit_id,
                "training_unit_ids": [u.unit_id for u in UNITS],
                "reference_unit_ids": [
                    u.unit_id for u in reference_units(UNITS, config.reference_fraction)
                ],
                "training_observations": sum(len(u.time) for u in UNITS),
                "seed_order": list(seeds),
                "member_anchors": [r["anchors"].tolist() for r in refs],
                "shared_anchors": common.tolist(),
            },
        )
        run_batch([(mode, s) for s in seeds for mode in modes], workers, args)
        for mode in modes:
            states = [read_entry(cache, mode, s, fit_id)["parameters"] for s in seeds]
            write_weights(
                output / (mode + ".pt"), dict(manifest, mode=mode, members=states)
            )
            print(f"Saved {mode}.pt ({len(states)} members)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "train_file", type=Path, help="Completed C-MAPSS training observations"
    )
    p.add_argument("output", type=Path)
    p.add_argument("--modes", nargs="+", choices=MODES, default=["member"])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed-start", "--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--members", type=int, default=len(DEFAULT_SEEDS))
    p.add_argument("--subset", choices=SUBSETS, help="Inferred for official filenames")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    add_fit_arguments(p)
    a = p.parse_args()
    fit_ensemble_files(
        a.train_file,
        a.output,
        config=FitConfig(**fit_overrides(a)),
        seeds=range(a.seed_start, a.seed_start + a.members),
        modes=a.modes,
        workers=a.workers,
        subset=a.subset,
        device=a.device,
    )


if __name__ == "__main__":
    main()
