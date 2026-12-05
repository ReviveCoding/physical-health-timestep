"""Atomic checkpoint and prediction I/O for C-MAPSS."""

from hashlib import sha256
from pathlib import Path

import torch
from cmapss import feature_schema
from devices import resolve_device
from pht import FitConfig, PHTEnsemble, PHTPredictor, validate_ensemble_options
from storage import atomic_write

FORMAT = "pht-cmapss-v2"
LEGACY_FORMAT = "pht-fd001-v1"


def write_weights(path, value):
    atomic_write(path, lambda stream: torch.save(value, stream))


def read_weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_ensemble(path, device="cpu"):
    device = resolve_device(device)
    with Path(path).open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        model_sha256 = digest.hexdigest()
        stream.seek(0)
        record = read_weights(stream)
    if record.get("format") not in (FORMAT, LEGACY_FORMAT):
        raise ValueError("Unsupported PHT checkpoint format.")
    subset = "FD001" if record["format"] == LEGACY_FORMAT else record["subset"]
    if tuple(record["features"]) != feature_schema(subset)[0]:
        raise ValueError(
            "The checkpoint feature order does not match its C-MAPSS subset."
        )
    config = FitConfig(**record["config"])
    validate_ensemble_options(record["mode"], record["seeds"])
    if len(record["seeds"]) != len(record["members"]) or not record["features"]:
        raise ValueError("Incomplete PHT ensemble checkpoint.")
    members = []
    with torch.random.fork_rng(devices=[]):
        for state in record["members"]:
            member = PHTPredictor(len(record["features"]), config)
            member.load_state_dict(state, strict=True)
            members.append(member)
    metadata = {
        k: record[k]
        for k in ("format", "features", "config", "mode", "seeds", "fit_id")
    }
    metadata["model_sha256"] = model_sha256
    metadata.update(subset=subset, training=record.get("training", {"device": "cpu"}))
    return PHTEnsemble(members).to(device), metadata
