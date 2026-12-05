"""Publish the five score tables and their verification record as one recoverable update."""

import csv
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from storage import write_json

SCOPES = {"endpoint": 0, "all_cycles_equal_engine": 1, "all_cycles_pooled": 2}
TABLES = (
    "rmse.csv",
    "paired_differences.csv",
    "endpoint_predictions.csv",
    "endpoint_subgroups.csv",
    "cap_interactions.csv",
)
FILES = (*TABLES, "verification.json")


def finish_pending(results):
    pending = results / ".score-pending"
    if pending.is_dir():
        for name in FILES:
            source = pending / name
            if source.exists():
                source.replace(results / name)
        pending.rmdir()


@contextmanager
def locked_results(results):
    results.mkdir(parents=True, exist_ok=True)
    with FileLock(str(results / ".scores.lock")):
        finish_pending(results)
        yield


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def block(row):
    return row["subset"], row.get("scope", "")


def publish_scores(results, tables, settings, proof):
    results = Path(results)
    with locked_results(results):
        existing = {name for name in FILES if (results / name).exists()}
        if existing and existing != set(FILES):
            raise ValueError(
                "Incomplete previous score tables. Restore the complete scores or use a new results directory."
            )
        previous = {}
        if existing:
            manifest = json.loads((results / "verification.json").read_text())
            previous = manifest["subsets"]
            retaining_rows = any(
                subset not in proof
                or (
                    old.get("scope", manifest["scope"]) == "all_cycles"
                    and proof[subset]["scope"] == "endpoints"
                )
                for subset, old in previous.items()
            )
            if (
                retaining_rows
                and "study_parameters" in settings
                and "study_parameters" not in manifest
            ):
                # Older score tables were produced with the fixed released protocol.
                from ablation import StudySettings, asdict

                original = StudySettings.from_record({})
                manifest["study_parameters"] = dict(
                    architecture=asdict(original.config),
                    seeds=list(original.seeds),
                    caps=list(original.caps),
                )
            if retaining_rows and any(
                manifest.get(k) != v for k, v in settings.items()
            ):
                raise ValueError(
                    "Retained rows use different bootstrap or scoring settings. Rescore all retained scopes together to change the settings."
                )
            for subset, old in previous.items():
                old.setdefault("scope", manifest["scope"])
                new = proof.get(subset)
                if (
                    new is None
                    or old["scope"] != "all_cycles"
                    or new["scope"] != "endpoints"
                ):
                    continue
                # Retaining earlier cycles is valid only for the same endpoint forecasts.
                old_end = [
                    r
                    for r in read_rows(results / "endpoint_predictions.csv")
                    if r["subset"] == subset
                ]
                new_end = [
                    {k: str(v) for k, v in r.items()}
                    for r in tables["endpoint_predictions.csv"]
                    if r["subset"] == subset
                ]
                if (
                    old.get("forecast_model_set", new["forecast_model_set"])
                    != new["forecast_model_set"]
                    or old_end != new_end
                ):
                    raise ValueError(
                        f"{subset} endpoint forecasts differ from the retained cycles. Rescore all_cycles for this subset."
                    )
                new["scope"] = "all_cycles"
        merged = {**previous, **proof}
        scopes = {item["scope"] for item in merged.values()}
        with TemporaryDirectory(prefix=".score-stage-", dir=results) as temp:
            stage = Path(temp) / "tables"
            stage.mkdir()
            for name in TABLES:
                rows = tables[name]
                if existing:
                    updated = {block(row) for row in rows}
                    rows = [
                        r for r in read_rows(results / name) if block(r) not in updated
                    ] + rows
                rows.sort(key=lambda r: (r["subset"], SCOPES.get(r.get("scope"), 0)))
                write_rows(stage / name, rows)
            write_json(
                stage / "verification.json",
                dict(
                    settings,
                    scope=next(iter(scopes)) if len(scopes) == 1 else "mixed",
                    subsets=merged,
                ),
            )
            stage.rename(results / ".score-pending")
            finish_pending(results)
