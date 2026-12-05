"""Run the previous single-seed FD001 entry point with the confirmed training defaults."""

import argparse
import contextlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from fd001 import FEATURES, completed_training_runs, read_histories
from pht import DEFAULT_CONFIG, FitConfig, prepare_units
from pht_config import DEFAULT_SEED, add_fit_arguments, fit_overrides
from predict import predict_file
from score import score_file
from train import fit_files

__all__ = ["read_histories", "train_units"]


def train_units(data_dir, config=DEFAULT_CONFIG):
    return prepare_units(
        completed_training_runs(Path(data_dir) / "train_FD001.txt"), config
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_dir", type=Path)
    add_fit_arguments(p)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    a = p.parse_args()
    config = FitConfig(**fit_overrides(a))
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        # Preserve a JSON-only stdout for callers that parse the previous CLI.
        with contextlib.redirect_stdout(sys.stderr):
            fit_files(
                a.data_dir / "train_FD001.txt",
                path,
                config=config,
                seed=a.seed,
                device=a.device,
            )
        inputs = predict_file(
            path / "single.pt",
            a.data_dir / "test_FD001.txt",
            path / "predictions.json",
            device=a.device,
        )
        scored = score_file(
            path / "predictions.json",
            a.data_dir / "RUL_FD001.txt",
            path / "scores.json",
        )
        fit = json.loads((path / "fit.json").read_text())
        anchors = json.loads((path / "training_anchors.json").read_text())
        epochs = {s: config.stage_epochs(s) for s in "fgh"}
        print(
            json.dumps(
                {
                    "subset": "FD001",
                    "seed": a.seed,
                    "epochs_per_stage": epochs["f"]
                    if len(set(epochs.values())) == 1
                    else None,
                    "stage_epochs": epochs,
                    "torch": fit["torch"],
                    "device": inputs.get("inference_device", "cpu"),
                    "threads": 1,
                    "train_engines": len(anchors["training_unit_ids"]),
                    "train_observations": anchors["training_observations"],
                    "reference_engines": len(anchors["reference_unit_ids"]),
                    "test_engines": scored["engine_count"],
                    "test_observations": sum(
                        r["last_observed_cycle"] for r in inputs["engines"]
                    ),
                    "sensor_and_operating_features": len(FEATURES),
                    "endpoint_rmse_official_labels_cycles": scored[
                        "secondary_raw_rmse"
                    ],
                    "endpoint_rmse_capped_labels_cycles": scored["primary_capped_rmse"],
                    "primary_capped_rmse": scored["primary_capped_rmse"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
