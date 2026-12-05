"""Blind, causal predictions for the RUL cap ablation, including all observed cycles."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import torch

import ablation as study
from cmapss import SUBSETS
from devices import device_info, resolve_device
from fd001 import read_histories
from pht import _SequenceRegressor, align_timeline
from storage import atomic_write


def regressor(state, device, config=None):
    config = study.CONFIG if config is None else config
    net = _SequenceRegressor(
        state["input_min"].numel(),
        config.hidden_size,
        config.head_size,
        config.dropout,
        config.num_layers,
        config.lstm_dropout,
    )
    net.load_state_dict(state, strict=True)
    return net.to(device).eval()


@torch.inference_mode()
def forecast(time, x, feature, clock, head, all_cycles=True, block_size=32):
    if feature != "pht":
        inputs = x if feature == "sensors" else torch.column_stack((x, time.to(x)))
        series = head(inputs)
        return series if all_cycles else series[-1:]
    anchors = clock(x)
    endpoint = head(torch.column_stack((x, align_timeline(time, anchors[-1]))))[-1:]
    if not all_cycles or len(time) == 1:
        return endpoint
    parts = []
    # G is unidirectional. For cutoff k only its output at k is used. Run H on
    # each new timeline separately, masking observations after each row's cutoff.
    for start in range(0, len(time) - 1, block_size):
        stop = min(start + block_size, len(time) - 1)
        cutoff = torch.arange(start, stop, device=x.device)
        idx = torch.arange(stop, device=x.device)
        valid = idx.unsqueeze(0) <= cutoff.unsqueeze(1)
        guide = anchors[cutoff, None] - (time[cutoff, None] - time[None, :stop]).to(x)
        features = x[:stop].expand(len(cutoff), -1, -1)
        inputs = torch.cat((features, guide.unsqueeze(-1)), dim=2)
        inputs.masked_fill_(~valid.unsqueeze(-1), 0)
        trajectory = head(inputs)
        parts.append(trajectory[torch.arange(len(cutoff), device=x.device), cutoff])
    return torch.cat([*parts, endpoint])


def output_path(output, subset, arm, scope):
    return Path(output) / subset / scope / (study.arm_name(*arm) + ".npz")


def model_states(output, subset, arm, backend):
    """Hash the exact CPU tensors that will be loaded, including fitted scales."""
    digest = hashlib.sha256()
    members = []
    for seed in study.read_settings(output).seeds:
        head = study.load_member(output, subset, *arm, seed, backend)
        clock = None
        if arm[0] == "pht":
            _, clock = study.get_clock(output, subset, arm[1], seed, backend)
        for role, state in (("H", head), ("G", clock or {})):
            for name, tensor in sorted(state.items()):
                array = tensor.detach().cpu().contiguous().numpy()
                digest.update(
                    json.dumps(
                        [seed, role, name, array.dtype.str, array.shape]
                    ).encode()
                    + b"\n"
                )
                digest.update(array.tobytes())
        members.append((head, clock))
    return members, digest.hexdigest()


def forecast_metadata(subset, arm, scope, backend, test_sha256, weights_sha256):
    return dict(
        forecast_format=2,
        protocol=study.PROTOCOL,
        subset=subset,
        arm=study.arm_name(*arm),
        scope=scope,
        backend=backend,
        test_sha256=test_sha256,
        weights_sha256=weights_sha256,
    )


def read_cached(path, expected, ids, lengths, seeds=None):
    seeds = study.DEFAULT_SEEDS if seeds is None else seeds
    """Validate a complete blind forecast before either reusing it or scoring it."""
    with np.load(path, allow_pickle=False) as record:
        if any(str(record[k]) != str(v) for k, v in expected.items()):
            raise ValueError(f"Forecast metadata differs in {path}.")
        runtime = str(record["inference_runtime"])
        if json.loads(runtime)["device"] != str(record["inference"]):
            raise ValueError(f"Inconsistent inference device in {path}.")
        if not (
            np.array_equal(record["seeds"], seeds)
            and np.array_equal(record["engine_ids"], ids)
            and np.array_equal(record["lengths"], lengths)
        ):
            raise ValueError(f"Forecast engine grid or member order differs in {path}.")
        values = record["forecasts"]
        rows = int(lengths.sum()) if expected["scope"] == "all_cycles" else len(ids)
        if (
            values.shape != (rows, len(seeds))
            or values.dtype != np.float32
            or not np.isfinite(values).all()
            or hashlib.sha256(values.tobytes()).hexdigest()
            != str(record["forecast_sha256"])
        ):
            raise ValueError(f"Incomplete or damaged forecasts in {path}.")
    return values, runtime


CACHE_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    EOFError,
    OSError,
    BadZipFile,
    ZlibError,
)


def predict_arm(data, output, subset, arm, backend, prediction_device, scope):
    settings = study.read_settings(output)
    path = output_path(output, subset, arm, scope)
    device = resolve_device(prediction_device)
    observations_file = study.checked_data(data, subset, "test")
    hists = read_histories(observations_file, subset=subset)
    all_cycles = scope == "all_cycles"
    lengths = np.array([len(t) for t, _ in hists.values()], dtype=np.int32)
    ids = np.array(list(hists), dtype=np.int32)
    members, weights_sha256 = model_states(output, subset, arm, backend)
    metadata = forecast_metadata(
        subset,
        arm,
        scope,
        backend,
        hashlib.sha256(observations_file.read_bytes()).hexdigest(),
        weights_sha256,
    )
    metadata.update(
        inference=str(device),
        inference_runtime=json.dumps(device_info(device), sort_keys=True),
    )
    if path.exists():
        try:
            read_cached(path, metadata, ids, lengths, settings.seeds)
        except CACHE_ERRORS:
            pass  # Legacy, stale or incomplete. Publish the replacement only after inference succeeds.
        else:
            return path
    histories = [(t.to(device), x.to(device)) for t, x in hists.values()]
    predictions = np.empty(
        (int(lengths.sum()) if all_cycles else len(ids), len(settings.seeds)),
        np.float32,
    )
    for column, (head_state, clock_state) in enumerate(members):
        head = regressor(head_state, device, settings.config)
        clock = (
            regressor(clock_state, device, settings.config)
            if clock_state is not None
            else None
        )
        values = [forecast(t, x, arm[0], clock, head, all_cycles) for t, x in histories]
        predictions[:, column] = torch.cat(values).cpu().numpy()
    if not np.isfinite(predictions).all():
        raise ValueError("Prediction contains non-finite values.")
    atomic_write(
        path,
        lambda stream: np.savez_compressed(
            stream,
            **metadata,
            seeds=settings.seeds,
            engine_ids=ids,
            lengths=lengths,
            forecasts=predictions,
            forecast_sha256=hashlib.sha256(predictions.tobytes()).hexdigest(),
        ),
    )
    return path


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from filelock import FileLock

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--scope", choices=("endpoints", "all_cycles"), default="endpoints")
    p.add_argument("--arms", nargs="+", help="Condition names from this run’s cap grid")
    a = p.parse_args()
    device = resolve_device(a.device)
    if a.workers < 1 or (device.type == "cuda" and a.workers != 1):
        p.error("Specify positive workers or one CUDA worker.")
    torch.set_num_threads(1)
    protocol = json.loads((a.output / "protocol.json").read_text())
    arms = study.conditions(study.StudySettings.from_record(protocol).caps)
    if a.arms and not set(a.arms) <= {study.arm_name(*arm) for arm in arms}:
        p.error("Unknown arm for this cap grid.")
    backend = protocol["backend"]["device"]
    if protocol["protocol"] != study.PROTOCOL:
        raise ValueError("Incompatible training protocol.")
    with FileLock(str(a.output / f".predict-{a.scope}.lock")):
        jobs = [
            (a.data, a.output, subset, arm, backend, str(device), a.scope)
            for subset in dict.fromkeys(a.subsets)
            for arm in arms
            if (not a.arms or study.arm_name(*arm) in a.arms)
        ]
        if a.workers == 1:
            for job in jobs:
                print(predict_arm(*job), flush=True)
        else:
            with ProcessPoolExecutor(
                max_workers=a.workers, initializer=torch.set_num_threads, initargs=(1,)
            ) as pool:
                for future in as_completed(
                    [pool.submit(predict_arm, *job) for job in jobs]
                ):
                    print(future.result(), flush=True)


if __name__ == "__main__":
    main()
