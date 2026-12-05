"""Optional deep ensembles of independently seeded PHT predictors."""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from filelock import FileLock
from torch import Tensor, nn

import pht
from devices import resolve_device
from pht import PHTPredictor, Prediction, TrainingUnit, observation_prefix
from pht_config import DEFAULT_CONFIG, DEFAULT_SEED, FitConfig, validate_seed

DEFAULT_SEEDS = tuple(range(DEFAULT_SEED, DEFAULT_SEED + 30))
MODES = ("member", "shared")


class PHTEnsemble(nn.Module):
    """Each member feeds its own inferred PHT to its own RUL model."""

    def __init__(self, members: Sequence[PHTPredictor]):
        super().__init__()
        if not members:
            raise ValueError("Supply at least one trained member.")
        self.members = nn.ModuleList(members)
        self.eval()

    @torch.inference_mode()
    def member_outputs(
        self, time: Tensor, sensors: Tensor, observed_steps: int | None = None
    ):
        t, x = observation_prefix(time, sensors, observed_steps)
        return [member(t, x) for member in self.members]

    @torch.inference_mode()
    def estimate_pht(
        self, time: Tensor, sensors: Tensor, observed_steps: int | None = None
    ) -> Tensor:
        t, x = observation_prefix(time, sensors, observed_steps)
        return (
            torch.stack([member.estimate_pht(t, x) for member in self.members])
            .double()
            .mean(0)
        )

    @torch.inference_mode()
    def forward(
        self, time: Tensor, sensors: Tensor, observed_steps: int | None = None
    ) -> Prediction:
        outputs = self.member_outputs(time, sensors, observed_steps)
        return Prediction(
            torch.stack([o.pht for o in outputs]).double().mean(0),
            torch.stack([o.rul for o in outputs]).double().mean(),
        )


def mean_anchors(references: Sequence[dict]) -> Tensor:
    return torch.stack([r["anchors"] for r in references]).double().mean(0).float()


def validate_ensemble_options(mode, seeds):
    if mode not in MODES:
        raise ValueError(f"Choose an ensemble mode from {MODES}.")
    for seed in seeds:
        validate_seed(seed)
    if not seeds or len({s % (2**64) for s in seeds}) != len(seeds):
        raise ValueError("Supply distinct ensemble seeds.")


def fit_ensemble(
    units: Sequence[TrainingUnit],
    *,
    config: FitConfig = DEFAULT_CONFIG,
    mode: str = "member",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    device: str | torch.device = "cpu",
) -> PHTEnsemble:
    """Fit a PHT ensemble from completed, labeled runs. Supports CPU and CUDA."""
    seeds = tuple(seeds)
    validate_ensemble_options(mode, seeds)
    runs = pht.prepare_units(units, config, resolve_device(device))
    references = [pht.fit_reference(runs, config, seed) for seed in seeds]
    common = mean_anchors(references) if mode == "shared" else None
    models = [
        pht.fit_predictor(
            runs, config, r, common if common is not None else r["anchors"]
        )
        for r in references
    ]
    return PHTEnsemble(models)


def combine_checkpoints(files, output):
    """Package independently trained single PHT checkpoints without fitting any network."""
    from checkpoints import (
        FORMAT,
        SINGLE_FORMAT,
        load_model,
        read_weights,
        write_weights,
    )

    output = Path(output).resolve()
    files = [Path(path).resolve() for path in files]
    if not files or output in files:
        raise ValueError("Supply single PHT files and a separate ensemble output.")
    states, seeds, sources, devices = [], [], [], []
    common = None
    for path in files:
        model, meta = load_model(path)
        if meta["format"] != SINGLE_FORMAT or not meta["train_sha256"]:
            raise ValueError(
                f"Expected a single PHT with training provenance in {path}."
            )
        identity = {
            key: meta[key] for key in ("subset", "features", "config", "train_sha256")
        }
        if common is not None and identity != common:
            raise ValueError(
                "Combining checkpoints requires the same training data, feature schema and FitConfig."
            )
        common = identity
        seeds.append(meta["seed"])
        sources.append(meta["model_sha256"])
        devices.append(meta["training"]["device"])
        states.append(model.state_dict())
    validate_ensemble_options("member", seeds)
    fit_id = hashlib.sha256(json.dumps(sources).encode()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"):
        if output.exists():
            if read_weights(output).get("fit_id") != fit_id:
                raise ValueError("The ensemble output already belongs to another fit.")
        else:
            record = {
                **common,
                "format": FORMAT,
                "mode": "member",
                "seeds": seeds,
                "fit_id": fit_id,
                "members": states,
                "source_model_sha256": sources,
                "training": {
                    "device": devices[0] if len(set(devices)) == 1 else "mixed",
                    "member_devices": devices,
                },
            }
            write_weights(output, record)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Combine trained single PHT checkpoints for ensemble inference."
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    print(combine_checkpoints(args.models, args.output))
