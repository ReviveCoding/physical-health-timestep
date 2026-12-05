"""Run independently checkpointed 360-epoch, 30-member C-MAPSS ablations."""

import argparse
import ctypes
import gc
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
for variable in ("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "DNNL_PRIMITIVE_CACHE_CAPACITY"):
    os.environ.setdefault(variable, "16")

import torch
from filelock import FileLock

import ablation as study
from cmapss import SUBSETS
from devices import device_info, resolve_device
from pht_config import DEFAULT_SEED, FitConfig, add_fit_arguments, fit_overrides
from storage import write_json


def init_worker():
    torch.set_num_threads(1)
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    gc.collect()


def execute(task):
    kind, details = task
    started = time.monotonic()
    if kind == "clock":
        study.train_clock(*details)
    else:
        study.train_member(*details)
    if sys.platform.startswith("linux"):
        gc.collect()
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim:
            trim(0)
    return (*details[2:-1], round(time.monotonic() - started, 1))


def run_jobs(tasks, workers):
    while tasks:
        if workers == 1:
            for task, path in tasks:
                if not path.exists():
                    print("done", execute(task), flush=True)
            return workers
        pending = [(t, p) for t, p in tasks if not p.exists()]
        if not pending:
            return workers
        try:
            method = "fork" if sys.platform.startswith("linux") else "spawn"
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context(method),
                initializer=init_worker if method == "spawn" else None,
            ) as pool:
                jobs = [pool.submit(execute, task) for task, path in pending]
                for future in as_completed(jobs):
                    print("done", future.result(), flush=True)
            return workers
        except BrokenProcessPool:
            workers = max(1, workers - 1)
            print(f"Retrying uncommitted members with {workers} workers.", flush=True)
    return workers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--phase", choices=("clock", "rul", "all"), default="all")
    p.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--refit-published",
        action="store_true",
        help="Fit the 120/120 arm on this host as a matched control.",
    )
    add_fit_arguments(p)
    p.add_argument(
        "--comparison-cap",
        type=int,
        default=125,
        help="Second study cap in cycles, compared with --rul-cap and raw",
    )
    p.add_argument("--seed-start", "--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--members", type=int, default=len(study.DEFAULT_SEEDS))
    a = p.parse_args()
    device = resolve_device(a.device)
    if a.workers < 1 or (device.type == "cuda" and a.workers != 1):
        p.error("Choose one or more CPU workers or one CUDA worker.")
    data, output = a.data.resolve(), a.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    backend = str(device)
    record = dict(
        protocol=study.PROTOCOL,
        architecture=study.asdict(FitConfig(**fit_overrides(a))),
        backend=device_info(device),
        seeds=list(range(a.seed_start, a.seed_start + a.members)),
    )
    if a.comparison_cap != 125:
        record["comparison_cap"] = a.comparison_cap
    settings = study.StudySettings.from_record(record)
    record["conditions"] = study.conditions(settings.caps)
    if a.refit_published:
        record["refit_published"] = True
    reuse = backend == "cpu" and not a.refit_published and settings.matches_published
    record = json.loads(json.dumps(record))
    with FileLock(str(output / ".study.lock")):
        manifest = output / "protocol.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            previous["architecture"] = study.asdict(
                FitConfig(**previous["architecture"])
            )
            if previous != record:
                raise ValueError(
                    "The output directory has a different study protocol or backend."
                )
        else:
            write_json(manifest, record)
        init_worker()
        subsets = tuple(dict.fromkeys(a.subsets))
        # Share the read-only training tensors across forked workers when running one
        # subset. This avoids simultaneous text parsing and duplicate input allocations.
        if (
            len(subsets) == 1
            and backend == "cpu"
            and sys.platform.startswith("linux")
            and a.workers > 1
        ):
            study.training_units(data, subsets[0], backend)
            gc.collect()
            trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
            if trim:
                trim(0)
        tasks = []
        if a.phase in ("clock", "all"):
            for subset in subsets:
                for f_cap in settings.caps:
                    if reuse and f_cap == "120":
                        continue
                    for seed in settings.seeds:
                        args = (data, output, subset, f_cap, seed, backend)
                        tasks.append(
                            (
                                ("clock", args),
                                study.clock_file(output, subset, f_cap, seed),
                            )
                        )
        if a.phase in ("rul", "all"):
            for subset in subsets:
                for feature, f_cap, h_cap in study.conditions(settings.caps):
                    if reuse and (feature, f_cap, h_cap) == (
                        "pht",
                        "120",
                        "120",
                    ):
                        continue
                    for seed in settings.seeds:
                        args = (
                            data,
                            output,
                            subset,
                            feature,
                            f_cap,
                            h_cap,
                            seed,
                            backend,
                        )
                        tasks.append(
                            (
                                ("rul", args),
                                study.member_file(
                                    output, subset, feature, f_cap, h_cap, seed
                                ),
                            )
                        )
        print(
            f"{len(tasks)} scheduled seed fits, {a.workers} workers, {backend}.",
            flush=True,
        )
        # Complete every dependency before its downstream task in a separate worker.
        workers = a.workers
        for phase in ("clock", "rul"):
            workers = run_jobs([item for item in tasks if item[0][0] == phase], workers)


if __name__ == "__main__":
    main()
