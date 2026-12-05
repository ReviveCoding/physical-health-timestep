"""Physical Health Timestep for remaining useful life, after Bae and Xi (2022).

The first network uses labeled training runs. The two deployment networks
accept only the sensor history and its labeled operating times up to a cutoff.
"""

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import torch
from cmapss import PAPER_RUL_CAP
from devices import resolve_device
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence


@dataclass(frozen=True)
class TrainingUnit:
    unit_id: str
    time: Tensor  # [T], in cycles, hours, or another shared operating unit
    sensors: Tensor  # [T, F], same feature order across units
    rul: Tensor  # [T], labeled in the same time unit


class Prediction(NamedTuple):
    pht: Tensor  # [T], aligned to the last supplied observation
    rul: Tensor  # scalar, prediction at that observation


def align_timeline(time: Tensor, last_pht: Tensor) -> Tensor:
    """Equation (2). Preserve time gaps, including gaps in irregular records."""
    return last_pht - (time[-1] - time).to(last_pht)


def reference_units(
    units: Sequence[TrainingUnit], fraction: float
) -> list[TrainingUnit]:
    """Longest observed durations first. Break ties by unit ID."""
    if not units or not 0 < fraction <= 1:
        raise ValueError("Supply training units and a reference fraction in (0, 1].")
    count = max(1, int(len(units) * fraction))
    ranked = sorted(units, key=lambda u: (-float(u.time[-1] - u.time[0]), u.unit_id))
    return ranked[:count]


def _observations(time: Tensor, sensors: Tensor, like: Tensor) -> tuple[Tensor, Tensor]:
    time = torch.as_tensor(time, device=like.device)
    sensors = torch.as_tensor(sensors, dtype=like.dtype, device=like.device)
    if (
        time.ndim != 1
        or time.numel() == 0
        or sensors.shape != (time.numel(), like.numel())
    ):
        raise ValueError(
            "Expected nonempty time [T] and sensors [T, fitted feature count]."
        )
    if not torch.isfinite(time).all() or not torch.isfinite(sensors).all():
        raise ValueError("Time and sensor values must be finite.")
    if not (time[1:] > time[:-1]).all():
        raise ValueError("Operating times must be strictly increasing within a unit.")
    return time, sensors


class _SequenceRegressor(nn.Module):
    def __init__(self, features: int, hidden_size: int, head_size: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(features, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_size),
            nn.Dropout(dropout),
            nn.Linear(head_size, 1),
        )
        self.register_buffer("input_min", torch.zeros(features))
        self.register_buffer("input_range", torch.ones(features))
        self.register_buffer("target_mean", torch.tensor(0.0))
        self.register_buffer("target_scale", torch.tensor(1.0))

    @torch.no_grad()
    def fit_scales(self, inputs: list[Tensor], targets: list[Tensor]) -> None:
        x, y = torch.cat(inputs), torch.cat(targets)
        self.input_min.copy_(x.amin(dim=0))
        span = x.amax(dim=0) - self.input_min
        self.input_range.copy_(torch.where(span > 0, span, 1.0))
        self.target_mean.copy_(y.mean())
        std = y.std(unbiased=False)
        self.target_scale.copy_(torch.where(std > 0, std, 1.0))

    def forward(self, x: Tensor) -> Tensor:
        h, _ = self.lstm((x - self.input_min) / self.input_range)
        return self.head(h).squeeze(-1) * self.target_scale + self.target_mean


@dataclass(frozen=True)
class FitConfig:
    epochs: int = 360
    batch_size: int = 16
    lr: float = 0.003
    reference_fraction: float = 0.4
    rul_cap: float = PAPER_RUL_CAP
    hidden_size: int = 35
    head_size: int = 50
    dropout: float = 0.5

    def __post_init__(self):
        object.__setattr__(self, "rul_cap", float(self.rul_cap))
        if min(self.epochs, self.batch_size, self.hidden_size, self.head_size) < 1:
            raise ValueError("Epochs, batch size and layer widths must be positive.")
        if not (0 < self.reference_fraction <= 1 and 0 <= self.dropout < 1):
            raise ValueError("Invalid reference fraction or dropout.")
        if not all(isfinite(x) and x > 0 for x in (self.lr, self.rul_cap)):
            raise ValueError("Learning rate and RUL cap must be finite and positive.")


DEFAULT_CONFIG = FitConfig()
DEFAULT_SEEDS = tuple(range(7, 37))
MODES = ("member", "shared")


class PHTPredictor(nn.Module):
    """Stages G and H. The inference interface accepts observation times and sensors only."""

    def __init__(self, features: int, config: FitConfig):
        super().__init__()
        sizes = (config.hidden_size, config.head_size, config.dropout)
        self.sensor_clock = _SequenceRegressor(features, *sizes)
        self.rul_network = _SequenceRegressor(features + 1, *sizes)

    def _clock_from_history(self, time: Tensor, sensors: Tensor) -> Tensor:
        return align_timeline(time, self.sensor_clock(sensors)[-1])

    def estimate_pht(self, time: Tensor, sensors: Tensor) -> Tensor:
        time, sensors = _observations(time, sensors, self.sensor_clock.input_min)
        return self._clock_from_history(time, sensors)

    def forward(self, time: Tensor, sensors: Tensor) -> Prediction:
        time, sensors = _observations(time, sensors, self.sensor_clock.input_min)
        pht = self._clock_from_history(time, sensors)
        rul = self.rul_network(torch.column_stack((sensors, pht)))[-1]
        return Prediction(pht, rul)


class PHTModel(PHTPredictor):
    """Single-member model with all three networks and legacy state_dict keys."""

    def __init__(
        self,
        features: int,
        hidden_size: int = 35,
        head_size: int = 50,
        dropout: float = 0.5,
    ):
        if features < 1:
            raise ValueError("The number of features must be positive.")
        config = FitConfig(
            hidden_size=hidden_size, head_size=head_size, dropout=dropout
        )
        teacher = _SequenceRegressor(features + 1, hidden_size, head_size, dropout)
        super().__init__(features, config)
        self.reference_clock = teacher


def observation_prefix(time: Tensor, sensors: Tensor, observed_steps: int | None):
    """Slice by observation count before any model reads the observations."""
    if observed_steps is None:
        return time, sensors
    if not isinstance(observed_steps, int) or not 1 <= observed_steps <= len(time):
        raise ValueError(
            "observed_steps must be between 1 and the number of observations."
        )
    return time[:observed_steps], sensors[:observed_steps]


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


def _fit_stage(
    network: _SequenceRegressor,
    inputs: list[Tensor],
    targets: list[Tensor],
    epochs: int,
    batch_size: int,
    lr: float,
) -> None:
    network.fit_scales(inputs, targets)
    network.train()
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    for _ in range(epochs):
        for batch in torch.randperm(len(inputs)).split(batch_size):
            indices = batch.tolist()
            xs, ys = [inputs[i] for i in indices], [targets[i] for i in indices]
            x = pad_sequence(xs, batch_first=True)
            y = pad_sequence(ys, batch_first=True)
            lengths = torch.tensor([len(v) for v in ys], device=y.device)
            observed = torch.arange(y.size(1), device=y.device) < lengths[:, None]
            # The forward-only LSTM sees right padding after all valid timesteps.
            error = (network(x) - y)[observed] / network.target_scale
            loss = error.square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Training produced a non-finite loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    network.eval()


def prepare_units(
    units: Sequence[TrainingUnit], config: FitConfig, device: str | torch.device = "cpu"
) -> list[TrainingUnit]:
    """Validate labeled runs and cap their RUL before it enters any learning stage."""
    if not units or len({u.unit_id for u in units}) != len(units):
        raise ValueError("Supply nonempty training data with unique engine IDs.")
    first = torch.as_tensor(units[0].sensors)
    if first.ndim != 2 or first.size(1) == 0:
        raise ValueError(
            "Training sensors must have shape [T,F] with at least one feature."
        )
    like = torch.empty(first.size(1), dtype=torch.float32, device=device)
    result = []
    for unit in units:
        t, x = _observations(unit.time, unit.sensors, like)
        y = torch.as_tensor(unit.rul, dtype=x.dtype, device=x.device)
        if y.shape != t.shape or not torch.isfinite(y).all() or (y < 0).any():
            raise ValueError(f"Invalid training RUL for {unit.unit_id}.")
        result.append(
            TrainingUnit(
                unit.unit_id,
                t.detach(),
                x.detach(),
                y.detach().clamp(max=config.rul_cap),
            )
        )
    return result


def _initialize_member(features: int, config: FitConfig):
    sizes = (config.hidden_size, config.head_size, config.dropout)
    # Keep F, G, H initialization order identical to the verified three-stage model.
    teacher = _SequenceRegressor(features + 1, *sizes)
    return teacher, PHTPredictor(features, config)


def _fit_reference_layer(teacher, units, config):
    refs = reference_units(units, config.reference_fraction)
    features = [torch.column_stack((u.sensors, u.rul)) for u in refs]
    _fit_stage(
        teacher,
        features,
        [u.time.to(u.sensors) for u in refs],
        config.epochs,
        config.batch_size,
        config.lr,
    )


@torch.no_grad()
def _reference_endpoints(teacher, units):
    return torch.stack(
        [teacher(torch.column_stack((u.sensors, u.rul)))[-1] for u in units]
    )


@contextmanager
def _seeded_member(seed, device):
    # Weights and shuffles use the CPU generator. Dropout uses the active backend.
    cuda_devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        yield


def fit_reference(units: Sequence[TrainingUnit], config: FitConfig, seed: int) -> dict:
    """Fit F on reference runs and store training PHTs and portable generator states."""
    device = units[0].sensors.device
    with _seeded_member(seed, device):
        teacher, _ = _initialize_member(units[0].sensors.size(1), config)
        _fit_reference_layer(teacher.to(device), units, config)
        record = {"seed": seed, "rng_after_reference": torch.get_rng_state()}
        if device.type == "cuda":
            record["cuda_rng_after_reference"] = torch.cuda.get_rng_state(device)
        record["anchors"] = _reference_endpoints(teacher, units).detach().cpu()
    return record


def mean_anchors(references: Sequence[dict]) -> Tensor:
    return torch.stack([r["anchors"] for r in references]).double().mean(0).float()


def _fit_deployment_layers(model, units, config, anchors):
    guides = [align_timeline(u.time, a) for u, a in zip(units, anchors, strict=True)]
    _fit_stage(
        model.sensor_clock,
        [u.sensors for u in units],
        guides,
        config.epochs,
        config.batch_size,
        config.lr,
    )
    features = [
        torch.column_stack((u.sensors, g)) for u, g in zip(units, guides, strict=True)
    ]
    _fit_stage(
        model.rul_network,
        features,
        [u.rul for u in units],
        config.epochs,
        config.batch_size,
        config.lr,
    )


def fit_predictor(
    units: Sequence[TrainingUnit], config: FitConfig, reference: dict, anchors: Tensor
) -> PHTPredictor:
    """Train G and H on observed training histories, using F-derived PHT for both."""
    if anchors.shape != (len(units),) or not torch.isfinite(anchors).all():
        raise ValueError("Expected one finite endpoint PHT per training engine.")
    device = units[0].sensors.device
    with _seeded_member(reference["seed"], device):
        _, model = _initialize_member(units[0].sensors.size(1), config)
        torch.set_rng_state(reference["rng_after_reference"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(reference["cuda_rng_after_reference"], device)
        _fit_deployment_layers(model.to(device), units, config, anchors.to(device))
    return model.eval()


def fit_pht(
    units: Sequence[TrainingUnit],
    *,
    reference_fraction: float = 0.4,
    epochs: int = 360,
    batch_size: int = 16,
    lr: float = 0.003,
    hidden_size: int = 35,
    head_size: int = 50,
    dropout: float = 0.5,
    device: str | torch.device = "cpu",
    rul_cap: float = PAPER_RUL_CAP,
) -> PHTModel:
    """Fit one complete member from the caller's torch RNG, as in the original API."""
    config = FitConfig(
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        reference_fraction=reference_fraction,
        rul_cap=rul_cap,
        hidden_size=hidden_size,
        head_size=head_size,
        dropout=dropout,
    )
    device = resolve_device(device)
    runs = prepare_units(units, config, device)
    model = PHTModel(runs[0].sensors.size(1), hidden_size, head_size, dropout).to(
        device
    )
    _fit_reference_layer(model.reference_clock, runs, config)
    anchors = _reference_endpoints(model.reference_clock, runs)
    _fit_deployment_layers(model, runs, config, anchors)
    return model.eval()


def validate_ensemble_options(mode, seeds):
    if mode not in MODES:
        raise ValueError(f"Choose an ensemble mode from {MODES}.")
    if not seeds or len(set(seeds)) != len(seeds):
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
    runs = prepare_units(units, config, resolve_device(device))
    references = [fit_reference(runs, config, seed) for seed in seeds]
    common = mean_anchors(references) if mode == "shared" else None
    models = [
        fit_predictor(runs, config, r, common if common is not None else r["anchors"])
        for r in references
    ]
    return PHTEnsemble(models)
