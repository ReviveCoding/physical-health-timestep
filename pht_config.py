"""Training configuration shared by a single PHT and its optional ensemble runner."""

import argparse
from dataclasses import dataclass, fields
from math import isfinite

from cmapss import PAPER_RUL_CAP


@dataclass(frozen=True)
class FitConfig:
    epochs: int = 360
    batch_size: int = 16
    lr: float = 0.003
    reference_fraction: float = 0.4
    rul_cap: float | None = PAPER_RUL_CAP
    hidden_size: int = 35
    head_size: int = 50
    dropout: float = 0.5
    epochs_f: int | None = None
    epochs_g: int | None = None
    epochs_h: int | None = None
    num_layers: int = 1
    lstm_dropout: float = 0.0
    optimizer: str = "adam"
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0

    def __post_init__(self):
        for name in (
            "epochs",
            "batch_size",
            "hidden_size",
            "head_size",
            "num_layers",
            "epochs_f",
            "epochs_g",
            "epochs_h",
        ):
            value = getattr(self, name)
            if name.startswith("epochs_") and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in (
            "reference_fraction",
            "rul_cap",
            "lr",
            "dropout",
            "lstm_dropout",
            "beta1",
            "beta2",
            "eps",
            "weight_decay",
        ):
            value = getattr(self, name)
            if name == "rul_cap" and value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, float(value))
        if not 0 < self.reference_fraction <= 1:
            raise ValueError("reference_fraction must be in (0, 1].")
        if self.rul_cap is not None and self.rul_cap <= 0:
            raise ValueError("rul_cap must be positive or None.")
        if self.lr <= 0 or self.eps <= 0 or self.weight_decay < 0:
            raise ValueError(
                "lr and eps must be positive and weight_decay nonnegative."
            )
        if any(
            not 0 <= p < 1
            for p in (self.dropout, self.lstm_dropout, self.beta1, self.beta2)
        ):
            raise ValueError("Dropout and Adam beta values must be in [0, 1).")
        if self.lstm_dropout and self.num_layers == 1:
            raise ValueError(
                "LSTM inter-layer dropout requires at least two LSTM layers."
            )
        if self.optimizer not in ("adam", "adamw"):
            raise ValueError("optimizer must be adam or adamw.")

    def stage_epochs(self, stage):
        return getattr(self, f"epochs_{stage}") or self.epochs


DEFAULT_CONFIG = FitConfig()
DEFAULT_SEED = 7


def validate_seed(seed):
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("A seed must be an integer in the PyTorch seed range.")


def parse_cap(value):
    if value.lower() in ("none", "raw"):
        return None
    try:
        return float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use a positive RUL cap or 'none'.") from error


def cap_label(cap):
    return "none" if cap is None else f"{cap:g}"


def add_fit_arguments(parser):
    group = parser.add_argument_group("PHT model and training")
    for field in fields(FitConfig):
        name, default = field.name, field.default
        kwargs = {"default": argparse.SUPPRESS}
        if name == "rul_cap":
            kind, help_text = (
                parse_cap,
                "RUL cap in cycles (default 120, 'none' for raw RUL)",
            )
        elif name.startswith("epochs_"):
            kind, help_text = (
                int,
                f"Epochs for stage {name[-1].upper()} (inherits --epochs)",
            )
        elif name == "reference_fraction":
            kind, help_text = (
                float,
                "Fraction of longest training runs used by F (default 0.4)",
            )
        elif name == "optimizer":
            kind, help_text = str, f"Optimizer (default {default})"
            kwargs["choices"] = ("adam", "adamw")
        else:
            kind, help_text = (
                type(default),
                f"{name.replace('_', ' ')} (default {default})",
            )
        flags = ["--" + name.replace("_", "-")]
        if name == "lr":
            flags.append("--learning-rate")
        group.add_argument(*flags, type=kind, help=help_text, **kwargs)


def fit_overrides(args):
    return {
        field.name: getattr(args, field.name)
        for field in fields(FitConfig)
        if hasattr(args, field.name)
    }
