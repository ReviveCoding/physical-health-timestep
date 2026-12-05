"""Atomic checkpoint and prediction I/O for C-MAPSS."""

from hashlib import sha256
from pathlib import Path

import torch

from cmapss import feature_schema
from devices import resolve_device
from pht import PHTPredictor
from pht_config import FitConfig, validate_seed
from storage import atomic_write

FORMAT = "pht-cmapss-v2"
SINGLE_FORMAT = "pht-single-v1"
LEGACY_FORMAT = "pht-fd001-v1"


def write_weights(path, value):
    atomic_write(path, lambda stream: torch.save(value, stream))


def read_weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_model(path, device="cpu"):
    device = resolve_device(device)
    with Path(path).open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        model_sha256 = digest.hexdigest()
        stream.seek(0)
        record = read_weights(stream)
    if record.get("format") not in (SINGLE_FORMAT, FORMAT, LEGACY_FORMAT):
        raise ValueError("Unsupported PHT checkpoint format.")
    subset = "FD001" if record["format"] == LEGACY_FORMAT else record["subset"]
    if tuple(record["features"]) != feature_schema(subset)[0]:
        raise ValueError(
            "The checkpoint feature order does not match its C-MAPSS subset."
        )
    config = FitConfig(**record["config"])
    metadata = {
        key: record[key] for key in ("format", "features", "config", "mode", "fit_id")
    }
    metadata.update(
        train_sha256=record.get("train_sha256"),
        model_sha256=model_sha256,
        subset=subset,
        training=record.get("training", {"device": "cpu"}),
    )
    with torch.random.fork_rng(devices=[]):
        if record["format"] == SINGLE_FORMAT:
            if record["mode"] != "single":
                raise ValueError("Invalid single PHT checkpoint mode.")
            validate_seed(record["seed"])
            model = PHTPredictor(len(record["features"]), config)
            model.load_state_dict(record["parameters"], strict=True)
            metadata["seed"] = record["seed"]
        else:
            from ensemble import PHTEnsemble, validate_ensemble_options

            validate_ensemble_options(record["mode"], record["seeds"])
            if len(record["seeds"]) != len(record["members"]):
                raise ValueError("Incomplete PHT ensemble checkpoint.")
            members = []
            for state in record["members"]:
                member = PHTPredictor(len(record["features"]), config)
                member.load_state_dict(state, strict=True)
                members.append(member)
            model = PHTEnsemble(members)
            metadata["seeds"] = record["seeds"]
    return model.to(device).eval(), metadata


def load_ensemble(path, device="cpu"):
    model, metadata = load_model(path, device)
    if metadata["format"] == SINGLE_FORMAT:
        raise ValueError("Use load_model for a single PHT checkpoint.")
    return model, metadata
