"""Physical Health Timestep for remaining useful life, after Bae and Xi (2022).

The first network uses labeled training runs. The two deployment networks
accept only the sensor history and its labeled operating times up to a cutoff.
"""

from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from devices import resolve_device
from pht_config import DEFAULT_CONFIG, FitConfig, validate_seed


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
    count = max(1, int(Decimal(str(fraction)) * len(units)))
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
    def __init__(
        self,
        features: int,
        hidden_size: int,
        head_size: int,
        dropout: float,
        num_layers: int = 1,
        lstm_dropout: float = 0.0,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            features,
            hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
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


class PHTPredictor(nn.Module):
    """Stages G and H. The inference interface accepts observation times and sensors only."""

    def __init__(self, features: int, config: FitConfig):
        super().__init__()
        sizes = (
            config.hidden_size,
            config.head_size,
            config.dropout,
            config.num_layers,
            config.lstm_dropout,
        )
        self.sensor_clock = _SequenceRegressor(features, *sizes)
        self.rul_network = _SequenceRegressor(features + 1, *sizes)

    def _clock_from_history(self, time: Tensor, sensors: Tensor) -> Tensor:
        return align_timeline(time, self.sensor_clock(sensors)[-1])

    def estimate_pht(
        self, time: Tensor, sensors: Tensor, observed_steps: int | None = None
    ) -> Tensor:
        time, sensors = observation_prefix(time, sensors, observed_steps)
        time, sensors = _observations(time, sensors, self.sensor_clock.input_min)
        return self._clock_from_history(time, sensors)

    def forward(
        self, time: Tensor, sensors: Tensor, observed_steps: int | None = None
    ) -> Prediction:
        time, sensors = observation_prefix(time, sensors, observed_steps)
        time, sensors = _observations(time, sensors, self.sensor_clock.input_min)
        pht = self._clock_from_history(time, sensors)
        rul = self.rul_network(torch.column_stack((sensors, pht)))[-1]
        return Prediction(pht, rul)


class PHTModel(PHTPredictor):
    """One complete PHT with its training teacher and its two inference networks."""

    def __init__(
        self,
        features: int,
        hidden_size: int = DEFAULT_CONFIG.hidden_size,
        head_size: int = DEFAULT_CONFIG.head_size,
        dropout: float = DEFAULT_CONFIG.dropout,
        *,
        num_layers: int = DEFAULT_CONFIG.num_layers,
        lstm_dropout: float = DEFAULT_CONFIG.lstm_dropout,
    ):
        if features < 1:
            raise ValueError("The number of features must be positive.")
        config = FitConfig(
            hidden_size=hidden_size,
            head_size=head_size,
            dropout=dropout,
            num_layers=num_layers,
            lstm_dropout=lstm_dropout,
        )
        teacher = _SequenceRegressor(
            features + 1, hidden_size, head_size, dropout, num_layers, lstm_dropout
        )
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


def _fit_stage(
    network: _SequenceRegressor,
    inputs: list[Tensor],
    targets: list[Tensor],
    epochs: int,
    batch_size: int,
    lr: float,
    config: FitConfig = DEFAULT_CONFIG,
) -> None:
    network.fit_scales(inputs, targets)
    network.train()
    optimizer_type = (
        torch.optim.Adam if config.optimizer == "adam" else torch.optim.AdamW
    )
    optimizer = optimizer_type(
        network.parameters(),
        lr=lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        weight_decay=config.weight_decay,
    )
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
                (y if config.rul_cap is None else y.clamp(max=config.rul_cap)).detach(),
            )
        )
    return result


def _initialize_member(features: int, config: FitConfig):
    sizes = (
        config.hidden_size,
        config.head_size,
        config.dropout,
        config.num_layers,
        config.lstm_dropout,
    )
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
        config.stage_epochs("f"),
        config.batch_size,
        config.lr,
        config,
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


def _fit_deployment_layers(model, units, config, anchors):
    guides = [align_timeline(u.time, a) for u, a in zip(units, anchors, strict=True)]
    _fit_stage(
        model.sensor_clock,
        [u.sensors for u in units],
        guides,
        config.stage_epochs("g"),
        config.batch_size,
        config.lr,
        config,
    )
    features = [
        torch.column_stack((u.sensors, g)) for u, g in zip(units, guides, strict=True)
    ]
    _fit_stage(
        model.rul_network,
        features,
        [u.rul for u in units],
        config.stage_epochs("h"),
        config.batch_size,
        config.lr,
        config,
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


def fit_single_prepared(runs, config, seed):
    """Fit one F, G and H on prepared training units and return their training anchors."""
    device = runs[0].sensors.device
    if seed is not None:
        validate_seed(seed)
    with _seeded_member(seed, device) if seed is not None else nullcontext():
        model = PHTModel(
            runs[0].sensors.size(1),
            config.hidden_size,
            config.head_size,
            config.dropout,
            num_layers=config.num_layers,
            lstm_dropout=config.lstm_dropout,
        ).to(device)
        _fit_reference_layer(model.reference_clock, runs, config)
        anchors = _reference_endpoints(model.reference_clock, runs)
        _fit_deployment_layers(model, runs, config, anchors)
    return model.eval(), anchors


def fit_pht(
    units: Sequence[TrainingUnit],
    *,
    config: FitConfig = DEFAULT_CONFIG,
    seed: int | None = None,
    device: str | torch.device = "cpu",
    **overrides,
) -> PHTModel:
    """Fit one PHT. Individual FitConfig keywords override the supplied configuration."""
    config = replace(config, **overrides)
    runs = prepare_units(units, config, resolve_device(device))
    model, _ = fit_single_prepared(runs, config, seed)
    return model


def __getattr__(name):
    # Legacy import paths. The base model never imports the optional ensemble during a fit.
    if name in {
        "DEFAULT_SEEDS",
        "MODES",
        "PHTEnsemble",
        "fit_ensemble",
        "mean_anchors",
        "validate_ensemble_options",
    }:
        import ensemble

        return getattr(ensemble, name)
    raise AttributeError(name)
