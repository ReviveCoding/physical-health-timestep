"""Make causal C-MAPSS predictions from observed times and sensors."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import torch

from checkpoints import LEGACY_FORMAT, SINGLE_FORMAT, load_model
from cmapss import select_subset
from devices import resolve_device
from fd001 import read_histories
from pht_config import FitConfig, cap_label
from storage import write_json

_UNSPECIFIED = object()


@torch.inference_mode()
def predict_file(
    model_file,
    observations_file,
    output_file,
    *,
    engine_id=None,
    observed_steps=None,
    device="cpu",
    expected_rul_cap=_UNSPECIFIED,
    expected_fit=None,
):
    model_file, observations_file, output_file = map(
        Path, (model_file, observations_file, output_file)
    )
    if output_file.resolve() in {model_file.resolve(), observations_file.resolve()}:
        raise ValueError("Choose a prediction output different from the inputs.")
    torch.set_num_threads(1)
    device = resolve_device(device)
    model, meta = load_model(model_file, device=device)
    single = meta["format"] == SINGLE_FORMAT
    seeds = [meta["seed"]] if single else meta["seeds"]
    if (
        expected_rul_cap is not _UNSPECIFIED
        and expected_rul_cap != meta["config"]["rul_cap"]
    ):
        raise ValueError(
            f"Expected RUL cap {cap_label(expected_rul_cap)}, checkpoint uses {cap_label(meta['config']['rul_cap'])}."
        )
    if expected_fit:
        actual = dict(
            **asdict(FitConfig(**meta["config"])),
            mode=meta["mode"],
            members=len(seeds),
            seed_start=seeds[0],
            seeds=tuple(seeds),
        )
        for field, expected in expected_fit.items():
            if actual[field] != expected:
                raise ValueError(
                    f"Checkpoint {field} mismatch: requested {expected}, stored {actual[field]}."
                )
    subset = select_subset(observations_file, meta["subset"])
    histories = read_histories(
        observations_file,
        subset=subset,
        engine_id=engine_id,
        observed_steps=observed_steps,
    )
    rows = []
    for engine, (time, x) in histories.items():
        if single:
            prediction = model(time, x)
            rows.append(
                dict(
                    engine_id=engine,
                    last_observed_cycle=int(time[-1]),
                    rul=prediction.rul.item(),
                    last_pht=prediction.pht[-1].item(),
                )
            )
            continue
        outputs = model.member_outputs(time, x)
        member_rul = [p.rul.item() for p in outputs]
        member_pht = [p.pht[-1].item() for p in outputs]
        rows.append(
            {
                "engine_id": engine,
                "last_observed_cycle": int(time[-1]),
                "mean_rul": fmean(member_rul),
                "mean_last_pht": fmean(member_pht),
                "member_rul": member_rul,
                "member_last_pht": member_pht,
            }
        )
    result = {
        "format": meta["format"],
        "mode": meta["mode"],
        "fit_id": meta["fit_id"],
        "model_sha256": meta["model_sha256"],
        "rul_cap": meta["config"]["rul_cap"],
        **({"seed": meta["seed"]} if single else {"seeds": seeds}),
        "observation_scope": "file_endpoint" if observed_steps is None else "prefix",
        "engines": rows,
    }
    if meta["format"] != LEGACY_FORMAT or device.type != "cpu":
        result.update(subset=subset, inference_device=str(device))
    write_json(output_file, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--engine", type=int, help="Request one engine by ID")
    p.add_argument(
        "--observed-steps",
        type=int,
        help="Use only the first N measurements of each selected engine",
    )
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    a = p.parse_args()
    result = predict_file(
        a.model,
        a.observations,
        a.output,
        device=a.device,
        engine_id=a.engine,
        observed_steps=a.observed_steps,
    )
    print(f"{len(result['engines'])} predictions ({result['mode']})")
