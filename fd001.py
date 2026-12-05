"""C-MAPSS observations and completed training histories."""

from pathlib import Path

import torch
from cmapss import SINGLE_SENSORS, feature_schema, select_subset
from pht import TrainingUnit

OPERATING_SETTINGS = (1, 2)
SENSORS = SINGLE_SENSORS
FEATURES, COLUMNS = feature_schema("FD001")


def read_histories(
    path: Path,
    *,
    subset: str | None = None,
    engine_id: int | None = None,
    observed_steps: int | None = None,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    if observed_steps is not None and observed_steps < 1:
        raise ValueError("observed_steps must be positive.")
    subset = select_subset(path, subset)
    _, columns = feature_schema(subset)
    groups = {}
    with Path(path).open(encoding="ascii") as stream:
        for line_number, row in enumerate(stream, 1):
            header = row.split(maxsplit=2)
            if not header:
                continue
            if len(header) < 2:
                raise ValueError(f"Row {line_number}: missing engine ID or cycle.")
            engine, cycle = int(header[0]), int(header[1])
            if engine_id is not None and engine != engine_id:
                continue
            if observed_steps is not None and cycle > observed_steps:
                continue
            values = row.split()
            if len(values) != 26:
                raise ValueError(f"Row {line_number}: expected 26 C-MAPSS columns.")
            time, x = groups.setdefault(engine, ([], []))
            if engine < 1 or cycle != len(time) + 1:
                raise ValueError(
                    f"Row {line_number}: invalid engine ID or cycle sequence."
                )
            time.append(cycle)
            x.append([float(values[k]) for k in columns])
            if (
                engine_id is not None
                and observed_steps is not None
                and cycle == observed_steps
            ):
                break
    if not groups:
        raise ValueError("No observations found.")
    if observed_steps is not None and any(
        len(t) != observed_steps for t, _ in groups.values()
    ):
        raise ValueError("An engine has fewer observations than the requested prefix.")
    return {
        i: (torch.tensor(t), torch.tensor(x, dtype=torch.float32))
        for i, (t, x) in sorted(groups.items())
    }


def completed_training_runs(path: Path, *, subset: str | None = None):
    return [
        TrainingUnit(str(i), t, x, (t[-1] - t).float())
        for i, (t, x) in read_histories(path, subset=subset).items()
    ]
