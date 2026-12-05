"""Train one member of the C-MAPSS timestep and RUL-cap comparison."""

import hashlib
import json
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import torch

from checkpoints import read_weights, write_weights
from devices import resolve_device
from fd001 import completed_training_runs
from pht import (
    DEFAULT_CONFIG,
    DEFAULT_SEEDS,
    _SequenceRegressor,
    _fit_stage,
    _initialize_member,
    _seeded_member,
    align_timeline,
    fit_reference,
)

CAPS = ("raw", "120", "125")
PROTOCOL = "pht-timestep-cap-v1"
CONFIG = DEFAULT_CONFIG
ROOT = Path(__file__).resolve().parent


def conditions():
    arms = [(feature, None, h) for feature in ("sensors", "lt") for h in CAPS]
    arms += [("pht", "raw", h) for h in CAPS]
    arms += [("pht", c, c) for c in ("120", "125")]
    arms += [("pht", c, "raw") for c in ("120", "125")]
    return arms


def arm_name(feature, f_cap, h_cap):
    return f"pht-f{f_cap}-h{h_cap}" if feature == "pht" else f"{feature}-h{h_cap}"


def cap_targets(values, cap):
    if cap not in CAPS:
        raise ValueError(f"Invalid RUL policy {cap}.")
    return values if cap == "raw" else values.clamp(max=int(cap))


def checked_data(data, subset, kind):
    manifest = json.loads((ROOT / "dataset_manifest.json").read_text())
    path = Path(data) / f"{kind}_{subset}.txt"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != manifest[subset][kind]["sha256"]
    ):
        raise ValueError(
            f"The {subset} {kind} checksum does not match the official data."
        )
    return path


@lru_cache(maxsize=2)
def training_units(data, subset, backend):
    path = checked_data(data, subset, "train")
    device = resolve_device(backend)
    return [
        replace(
            u,
            time=u.time.to(device),
            sensors=u.sensors.to(device),
            rul=u.rul.to(device),
        )
        for u in completed_training_runs(path, subset=subset)
    ]


def clock_file(output, subset, f_cap, seed):
    return Path(output) / subset / "clocks" / f_cap / f"seed_{seed:02d}.pt"


def member_file(output, subset, feature, f_cap, h_cap, seed):
    return (
        Path(output)
        / subset
        / "members"
        / arm_name(feature, f_cap, h_cap)
        / f"seed_{seed:02d}.pt"
    )


def save_rng(device):
    states = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        states["cuda"] = torch.cuda.get_rng_state(device)
    return states


def load_rng(states, device):
    torch.set_rng_state(states["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(states["cuda"], device)


def cpu_state(network):
    return {key: value.detach().cpu() for key, value in network.state_dict().items()}


def train_clock(data, output, subset, f_cap, seed, backend):
    path = clock_file(output, subset, f_cap, seed)
    if path.exists():
        return
    units = training_units(data, subset, backend)
    device = units[0].sensors.device
    teacher_units = [replace(u, rul=cap_targets(u.rul, f_cap)) for u in units]
    ref = fit_reference(teacher_units, CONFIG, seed)
    with _seeded_member(seed, device):
        _, model = _initialize_member(units[0].sensors.size(1), CONFIG)
        torch.set_rng_state(ref["rng_after_reference"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ref["cuda_rng_after_reference"], device)
        anchors = ref["anchors"].to(device)
        targets = [
            align_timeline(u.time, a) for u, a in zip(units, anchors, strict=True)
        ]
        clock = model.sensor_clock.to(device)
        _fit_stage(
            clock,
            [u.sensors for u in units],
            targets,
            CONFIG.epochs,
            CONFIG.batch_size,
            CONFIG.lr,
        )
        record = dict(
            protocol=PROTOCOL,
            subset=subset,
            f_cap=f_cap,
            seed=seed,
            backend=backend,
            anchors=anchors.cpu(),
            clock=cpu_state(clock),
            after_g=save_rng(device),
            epochs=CONFIG.epochs,
        )
    write_weights(path, record)


def released_file(subset, name):
    rel = f"runs/{subset}/{name}"
    expected = json.loads((ROOT / "SHA256.json").read_text())[rel]
    path = ROOT / rel
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Released file failed verification: {rel}")
    return path


@lru_cache(maxsize=4)
def released_clock(subset):
    fit = json.loads(released_file(subset, "fit.json").read_text())
    anchor = json.loads(released_file(subset, "training_anchors.json").read_text())
    bundle = read_weights(released_file(subset, "member.pt"))
    if (
        fit["config"] != asdict(CONFIG)
        or fit["seeds"] != list(DEFAULT_SEEDS)
        or anchor["fit_id"] != fit["fit_id"]
        or anchor["seed_order"] != fit["seeds"]
        or bundle["seeds"] != fit["seeds"]
        or bundle["fit_id"] != fit["fit_id"]
        or bundle["mode"] != "member"
        or fit.get("training", {}).get("device", "cpu") != "cpu"
    ):
        raise ValueError(f"The released {subset} ensemble does not match the study.")
    return anchor, bundle


@lru_cache(maxsize=4)
def use_published(output, backend):
    if backend != "cpu":
        return False
    manifest = json.loads((Path(output) / "protocol.json").read_text())
    return not manifest.get("refit_published", False)


def get_clock(output, subset, cap, seed, backend):
    if cap == "120" and use_published(output, backend):
        anchor, bundle = released_clock(subset)
        index = bundle["seeds"].index(seed)
        prefix = "sensor_clock."
        clock = {
            k[len(prefix) :]: v
            for k, v in bundle["members"][index].items()
            if k.startswith(prefix)
        }
        return torch.tensor(anchor["member_anchors"][index], dtype=torch.float32), clock
    item = read_weights(clock_file(output, subset, cap, seed))
    check_clock(item, subset, cap, seed, backend)
    return item["anchors"], item["clock"]


def check_clock(item, subset, cap, seed, backend):
    expected = (PROTOCOL, subset, cap, seed, backend, CONFIG.epochs)
    actual = tuple(
        item[k] for k in ("protocol", "subset", "f_cap", "seed", "backend", "epochs")
    )
    if expected != actual:
        raise ValueError("Clock checkpoint does not match the requested fit.")


@torch.no_grad()
def initialize_head(features, feature, seed, device):
    with _seeded_member(seed, device):
        _, model = _initialize_member(features, CONFIG)
        full = model.rul_network
        if feature != "sensors":
            return full.to(device)
        head = _SequenceRegressor(
            features, CONFIG.hidden_size, CONFIG.head_size, CONFIG.dropout
        )
        # All shared parameters start identically across arms, including the sensor columns.
        reference = dict(full.named_parameters())
        for name, parameter in head.named_parameters():
            source = reference[name]
            if name == "lstm.weight_ih_l0":
                source = source[:, :features]
            parameter.copy_(source)
        return head.to(device)


def training_inputs(units, feature, anchors=None):
    if feature == "sensors":
        return [u.sensors for u in units]
    if feature == "lt":
        times = [u.time.to(u.sensors) for u in units]
    elif feature == "pht":
        if (
            anchors is None
            or anchors.shape != (len(units),)
            or not torch.isfinite(anchors).all()
        ):
            raise ValueError(
                "Expected one finite PHT anchor per completed training unit."
            )
        times = [align_timeline(u.time, a) for u, a in zip(units, anchors, strict=True)]
    else:
        raise ValueError(f"Unknown feature {feature}.")
    return [
        torch.column_stack((u.sensors, t)) for u, t in zip(units, times, strict=True)
    ]


def train_member(data, output, subset, feature, f_cap, h_cap, seed, backend):
    path = member_file(output, subset, feature, f_cap, h_cap, seed)
    if path.exists():
        return
    if (feature, f_cap, h_cap) not in conditions():
        raise ValueError("Unknown comparison condition.")
    units = training_units(data, subset, backend)
    device = units[0].sensors.device
    # The random stream for H depends on training batch shapes, independent of RUL values.
    # A common stream pairs minibatch shuffles and dropout across all cap and input arms.
    common = read_weights(clock_file(output, subset, "raw", seed))
    check_clock(common, subset, "raw", seed, backend)
    anchors = None
    if feature == "pht":
        anchors, _ = get_clock(output, subset, f_cap, seed, backend)
        anchors = anchors.to(device)
    xs = training_inputs(units, feature, anchors)
    ys = [cap_targets(u.rul, h_cap) for u in units]
    head = initialize_head(units[0].sensors.size(1), feature, seed, device)
    with _seeded_member(seed, device):
        load_rng(common["after_g"], device)
        _fit_stage(head, xs, ys, CONFIG.epochs, CONFIG.batch_size, CONFIG.lr)
    write_weights(
        path,
        dict(
            protocol=PROTOCOL,
            subset=subset,
            feature=feature,
            f_cap=f_cap,
            h_cap=h_cap,
            seed=seed,
            epochs=CONFIG.epochs,
            backend=backend,
            head=cpu_state(head),
        ),
    )


def load_member(output, subset, feature, f_cap, h_cap, seed, backend):
    if feature == "pht" and f_cap == h_cap == "120" and use_published(output, backend):
        _, bundle = released_clock(subset)
        state = bundle["members"][bundle["seeds"].index(seed)]
        prefix = "rul_network."
        head = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    else:
        record = read_weights(member_file(output, subset, feature, f_cap, h_cap, seed))
        keys = (
            "protocol",
            "subset",
            "feature",
            "f_cap",
            "h_cap",
            "seed",
            "backend",
            "epochs",
        )
        if tuple(record[k] for k in keys) != (
            PROTOCOL,
            subset,
            feature,
            f_cap,
            h_cap,
            seed,
            backend,
            CONFIG.epochs,
        ):
            raise ValueError("RUL checkpoint does not match the requested fit.")
        head = record["head"]
    return head
