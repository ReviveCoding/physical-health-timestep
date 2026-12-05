"""Input columns and filename-to-subset checks for NASA C-MAPSS."""

import re
from pathlib import Path

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
# Sec. 4.3.3 adopts 120 cycles for the paper's literature comparison.
PAPER_RUL_CAP = 120.0
SINGLE_SENSORS = (2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)


def select_subset(path, requested=None):
    match = re.fullmatch(
        r"(?:train|test|RUL)_(FD\d{3})\.txt", Path(path).name, re.IGNORECASE
    )
    detected = match[1].upper() if match else None
    subset = (requested or detected or "FD001").upper()
    if subset not in SUBSETS or (detected is not None and detected != subset):
        raise ValueError(f"Subset {subset} is incompatible with {Path(path).name}.")
    return subset


def feature_schema(subset):
    if subset not in SUBSETS:
        raise ValueError(f"Unknown C-MAPSS subset {subset}.")
    if subset in ("FD001", "FD003"):
        settings, sensors = (1, 2), SINGLE_SENSORS
    else:
        settings, sensors = (1, 2, 3), range(1, 22)
    names = tuple(f"OS{i}" for i in settings) + tuple(f"S{i}" for i in sensors)
    cols = tuple(1 + i for i in settings) + tuple(4 + i for i in sensors)
    return names, cols
