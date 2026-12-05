"""Blind, causal predictions for the RUL cap ablation, including all observed cycles."""

import argparse
import hashlib
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import torch

import ablation as study
from cmapss import SUBSETS
from devices import resolve_device
from fd001 import read_histories
from pht import _SequenceRegressor, align_timeline
from storage import atomic_write


def regressor(state, device):
    net = _SequenceRegressor(
        state["input_min"].numel(),
        study.CONFIG.hidden_size,
        study.CONFIG.head_size,
        study.CONFIG.dropout,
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


def predict_arm(data, output, subset, arm, backend, prediction_device, scope):
    path = output_path(output, subset, arm, scope)
    if path.exists():
        return path
    feature, f_cap, h_cap = arm
    device = resolve_device(prediction_device)
    observations_file = study.checked_data(data, subset, "test")
    hists = read_histories(observations_file, subset=subset)
    histories = [(t.to(device), x.to(device)) for t, x in hists.values()]
    all_cycles = scope == "all_cycles"
    lengths = np.array([len(t) for t, _ in histories], dtype=np.int32)
    ids = np.array(list(hists), dtype=np.int32)
    predictions = np.empty(
        (int(lengths.sum()) if all_cycles else len(ids), len(study.DEFAULT_SEEDS)),
        np.float32,
    )
    for column, seed in enumerate(study.DEFAULT_SEEDS):
        head = regressor(study.load_member(output, subset, *arm, seed, backend), device)
        clock = None
        if feature == "pht":
            _, state = study.get_clock(output, subset, f_cap, seed, backend)
            clock = regressor(state, device)
        values = [
            forecast(t, x, feature, clock, head, all_cycles) for t, x in histories
        ]
        predictions[:, column] = torch.cat(values).cpu().numpy()
    if not np.isfinite(predictions).all():
        raise ValueError("Prediction contains non-finite values.")
    atomic_write(
        path,
        lambda stream: np.savez_compressed(
            stream,
            protocol=study.PROTOCOL,
            subset=subset,
            arm=study.arm_name(*arm),
            backend=backend,
            inference=str(device),
            scope=scope,
            seeds=study.DEFAULT_SEEDS,
            engine_ids=ids,
            lengths=lengths,
            forecasts=predictions,
            test_sha256=hashlib.sha256(observations_file.read_bytes()).hexdigest(),
        ),
    )
    return path


def main():
    import json
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from filelock import FileLock

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--scope", choices=("endpoints", "all_cycles"), default="endpoints")
    p.add_argument(
        "--arms", nargs="+", choices=[study.arm_name(*a) for a in study.conditions()]
    )
    a = p.parse_args()
    device = resolve_device(a.device)
    if a.workers < 1 or (device.type == "cuda" and a.workers != 1):
        p.error("Specify positive workers or one CUDA worker.")
    torch.set_num_threads(1)
    protocol = json.loads((a.output / "protocol.json").read_text())
    backend = protocol["backend"]["device"]
    if protocol["protocol"] != study.PROTOCOL:
        raise ValueError("Incompatible training protocol.")
    with FileLock(str(a.output / f".predict-{a.scope}.lock")):
        jobs = [
            (a.data, a.output, subset, arm, backend, str(device), a.scope)
            for subset in a.subsets
            for arm in study.conditions()
            if (not a.arms or study.arm_name(*arm) in a.arms)
            and not output_path(a.output, subset, arm, a.scope).exists()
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
