"""Replay C-MAPSS predictions on their recorded device and verify prefix invariance."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from checkpoints import load_model
from fd001 import read_histories
from predict import predict_file
from storage import write_json


def verify_weights(models, results, observations):
    models, results, observations = map(Path, (models, results, observations))
    torch.set_num_threads(1)
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        modes = [
            mode
            for mode in ("single", "member", "shared")
            if (models / (mode + ".pt")).is_file()
        ]
        if not modes:
            raise ValueError("No PHT checkpoints to verify.")
        for mode in modes:
            model_file = models / (mode + ".pt")
            saved = json.loads((results / f"predictions_{mode}.json").read_text())
            device = saved.get("inference_device", "cpu")
            replay = predict_file(
                model_file, observations, Path(tmp) / (mode + ".json"), device=device
            )
            if replay != saved:
                raise ValueError(
                    f"Saved predictions could not be reproduced from {model_file}."
                )
            net, meta = load_model(model_file, device=device)
            engine = min(r["engine_id"] for r in saved["engines"])
            t, x = read_histories(
                observations, subset=meta["subset"], engine_id=engine
            )[engine]
            if len(t) < 2:
                raise ValueError("Need at least two observations for the prefix test.")
            k = max(1, len(t) // 2)
            changed = x.clone()
            changed[k:] = float("nan")
            if mode == "single":
                with torch.inference_mode():
                    a = [net(t[:k], x[:k])]
                    b = [net(t, changed, observed_steps=k)]
                networks = [net]
            else:
                a = net.member_outputs(t[:k], x[:k])
                b = net.member_outputs(t, changed, k)
                networks = net.members
            for aa, bb in zip(a, b, strict=True):
                if not torch.equal(aa.pht, bb.pht) or not torch.equal(aa.rul, bb.rul):
                    raise ValueError(f"Future suffix changed an output in {mode}.")
            prefix = predict_file(
                model_file,
                observations,
                Path(tmp) / "prefix.json",
                engine_id=engine,
                observed_steps=k,
                device=device,
            )
            file_row = prefix["engines"][0]
            values = [file_row["rul"]] if mode == "single" else file_row["member_rul"]
            if file_row["last_observed_cycle"] != int(t[k - 1]) or values != [
                v.rul.item() for v in a
            ]:
                raise ValueError("The file cutoff differs from explicit truncation.")
            report[mode] = {
                "replayed_engine_predictions": len(saved["engines"]),
                "replayed_member_predictions": len(saved["engines"]) * len(networks),
                "prefix_engine": engine,
                "observed_steps": k,
                "same_pht_and_rul_after_future_suffix_changed": len(a),
                "checkpoint_contains_only_sensor_clock_and_rul_network": all(
                    key.startswith(("sensor_clock.", "rul_network."))
                    for model in networks
                    for key in model.state_dict()
                ),
            }
            if not report[mode][
                "checkpoint_contains_only_sensor_clock_and_rul_network"
            ]:
                raise ValueError("Training-only state appeared in a deployment member.")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    data = verify_weights(a.models, a.results, a.observations)
    if a.output:
        write_json(a.output, data)
    print(json.dumps(data, indent=2))
