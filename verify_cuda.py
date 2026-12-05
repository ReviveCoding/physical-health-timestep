"""Run all PHT stages and both ensemble modes on a real CUDA device."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from checkpoints import load_ensemble, read_weights
from cmapss import PAPER_RUL_CAP
from devices import device_info, resolve_device
from fd001 import read_histories
from pht import MODES, FitConfig
from predict import predict_file
from score import score_file
from storage import write_json
from train import fit_files


def write_signals(path, lengths):
    with path.open("w", encoding="ascii") as stream:
        for unit, length in enumerate(lengths, 1):
            for cycle in range(1, length + 1):
                features = [f"{(unit + k * cycle / 50):.4f}" for k in range(1, 25)]
                print(unit, cycle, *features, file=stream)


def copy_first_units(source, dest, count):
    with source.open("rb") as inp, dest.open("wb") as out:
        for line in inp:
            if int(line.split(maxsplit=1)[0]) > count:
                break
            out.write(line)


def verify_cuda(device="cuda", data=None):
    device = resolve_device(device)
    if device.type != "cuda":
        raise ValueError("Select a CUDA device for hardware verification.")
    report = {
        "training": device_info(device),
        "subset": "FD004",
        "input_features": 24,
        "fixture": "NASA C-MAPSS (first five train and first two test engines)"
        if data
        else "synthetic",
        "rul_cap": PAPER_RUL_CAP,
        "epochs_per_stage": 2,
        "seeds": [7, 8],
        "prediction_cpu_gpu_rtol": 1e-4,
        "prediction_cpu_gpu_atol": 1e-3,
        "modes": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, test, run = (
            root / "train_FD004.txt",
            root / "test_FD004.txt",
            root / "fit",
        )
        if data is None:
            write_signals(train, [21, 128, 32, 123, 18])
            write_signals(test, [12, 15])
        else:
            data = Path(data)
            copy_first_units(data / train.name, train, 5)
            copy_first_units(data / test.name, test, 2)
        report["train_engine_lengths"] = [
            len(t) for t, _ in read_histories(train).values()
        ]
        report["test_engine_lengths"] = [
            len(t) for t, _ in read_histories(test).values()
        ]
        config = FitConfig(epochs=2, rul_cap=PAPER_RUL_CAP)
        fit_files(train, run, config=config, seeds=[7, 8], modes=MODES, device=device)
        for seed in report["seeds"]:
            ref = read_weights(run / "cache" / "reference" / f"seed_{seed:02d}.pt")
            if (
                "cuda_rng_after_reference" not in ref
                or ref["anchors"].device.type != "cpu"
            ):
                raise AssertionError(
                    "Missing CUDA generator state or portable training PHTs."
                )
        for mode in MODES:
            output = root / f"{mode}_gpu.json"
            gpu = predict_file(run / f"{mode}.pt", test, output, device=device)
            cpu = predict_file(
                run / f"{mode}.pt", test, root / f"{mode}_cpu.json", device="cpu"
            )
            net, meta = load_ensemble(run / f"{mode}.pt", device)
            if next(net.parameters()).device != device or meta["training"][
                "device"
            ] != str(device):
                raise AssertionError("The training or inference device does not match.")
            if any(
                v.device.type != "cpu"
                for member in read_weights(run / f"{mode}.pt")["members"]
                for v in member.values()
            ):
                raise AssertionError("Deployment checkpoint is not portable.")
            t, x = read_histories(test)[1]
            k = len(t) // 2
            x_corrupt = x.clone()
            x_corrupt[k:] = torch.nan
            first = net.member_outputs(t[:k], x[:k])
            second = net.member_outputs(t, x_corrupt, k)
            for a, b in zip(first, second, strict=True):
                if (
                    a.rul.device != device
                    or not torch.equal(a.rul, b.rul)
                    or not torch.equal(a.pht, b.pht)
                ):
                    raise AssertionError("GPU prefix invariance failed.")
            errors = []
            for a, b in zip(gpu["engines"], cpu["engines"], strict=True):
                for key in ("member_rul", "member_last_pht"):
                    av, bv = torch.tensor(a[key]), torch.tensor(b[key])
                    torch.testing.assert_close(av, bv, rtol=1e-4, atol=1e-3)
                    errors.extend((av - bv).abs().tolist())
            report["modes"][mode] = {
                "portable_checkpoint": True,
                "cuda_training_and_inference": True,
                "prefix_checked_members": len(first),
                "max_abs_cpu_cuda_difference_cycles": max(errors),
            }
        # Endpoint labels first enter here, after every blind prediction file exists.
        labels = root / "RUL_FD004.txt"
        truth = (
            [145, 32]
            if data is None
            else [float(t) for t in (data / labels.name).read_text().split()[:2]]
        )
        labels.write_text("\n".join(map(str, truth)) + "\n", encoding="ascii")
        for mode in MODES:
            s = score_file(
                root / f"{mode}_gpu.json", labels, root / f"scores_{mode}.json"
            )
            if (
                s["rul_cap"] != config.rul_cap
                or s["labels_above_cap"] != sum(t > config.rul_cap for t in truth)
                or s["engine_count"] != 2
            ):
                raise AssertionError("Endpoint scoring failed.")
    torch.cuda.synchronize(device)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--data", type=Path, help="Verify on a small sample of real FD004 runs"
    )
    args = p.parse_args()
    result = verify_cuda(args.device, args.data)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))
