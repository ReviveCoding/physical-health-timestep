"""Verify C-MAPSS RMSEs from repository endpoint CSVs or a compact all-cycle archive."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
CAPS = ("120", "125", "raw")
SCOPES = ("endpoint", "all_cycles_equal_engine", "all_cycles_pooled")
# Independent contract of the released experiment, including both F-only controls.
ARMS = {
    f"{feature}-h{h}": (feature, "", h, "core")
    for feature in ("sensors", "lt")
    for h in CAPS
}
ARMS.update({f"pht-fraw-h{h}": ("pht", "raw", h, "core") for h in CAPS})
for cap in ("120", "125"):
    ARMS[f"pht-f{cap}-h{cap}"] = ("pht", cap, cap, "core")
    ARMS[f"pht-f{cap}-hraw"] = ("pht", cap, "raw", "additional")


def indexed_rows(read, filename, keys, expected):
    reader = csv.DictReader(io.StringIO(read(filename).decode("utf-8-sig")))
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError(f"Missing or duplicate columns in {filename}.")
    rows = {}
    for row in reader:
        key = tuple(row[k] for k in keys)
        if key in rows or key not in expected:
            raise ValueError(f"Unexpected or duplicate {key} in {filename}.")
        rows[key] = row
    if rows.keys() != expected:
        raise ValueError(
            f"Missing rows in {filename}: {sorted(expected - rows.keys())}"
        )
    return rows


def reported_tables(read):
    scores = indexed_rows(
        read,
        "rmse.csv",
        ("subset", "scope", "arm"),
        {(s, scope, a) for s in SUBSETS for scope in SCOPES for a in ARMS},
    )
    headline = indexed_rows(
        read,
        "PHT_Timestep_RUL_Endpoint_RMSE.csv",
        ("condition",),
        {(a,) for a in ARMS},
    )
    for (arm,), row in headline.items():
        fields = ("timestep", "PHT_train_RUL", "final_train_RUL", "study_set")
        if tuple(row[k] for k in fields) != ARMS[arm]:
            raise ValueError(
                f"Incorrect training condition for {arm} in the headline table."
            )
    return scores, headline


def check_official_labels(raw, subset, manifest, official_data):
    if official_data is not None:
        truth_file = Path(official_data) / f"RUL_{subset}.txt"
        if (
            hashlib.sha256(truth_file.read_bytes()).hexdigest()
            != manifest[subset]["RUL"]["sha256"]
        ):
            raise ValueError(f"{subset} official RUL checksum differs.")
        np.testing.assert_array_equal(raw, np.loadtxt(truth_file))


def compare_scores(values, scores, headline, subset, scope, cap, arms):
    reported = [float(scores[subset, scope, a]["RMSE_eval_" + cap]) for a in arms]
    np.testing.assert_allclose(values, reported, rtol=0, atol=1e-10, equal_nan=False)
    if scope == "endpoint":
        displayed = [float(headline[(a,)][f"{subset}_eval_{cap}"]) for a in arms]
        np.testing.assert_allclose(
            values,
            displayed,
            rtol=0,
            atol=1e-10,
            equal_nan=False,
            err_msg=f"{subset} headline RMSE ({cap})",
        )
    return float(np.max(np.abs(values - reported)))


def verify_endpoints(directory, official_data=None):
    """Recompute 13 arms x 3 label policies per subset from one prediction per engine."""

    def read(name):
        return (directory / name).read_bytes()

    manifest = json.loads(
        (Path(__file__).resolve().parent.parent / "dataset_manifest.json").read_bytes()
    )
    scores, headline = reported_tables(read)
    grid = {
        (s, str(i)) for s in SUBSETS for i in range(1, manifest[s]["test"]["units"] + 1)
    }
    rows = indexed_rows(read, "endpoint_predictions.csv", ("subset", "engine_id"), grid)
    arms = list(ARMS)
    checks = {}
    for subset in SUBSETS:
        expected = manifest[subset]["test"]
        engines = [rows[subset, str(i)] for i in range(1, expected["units"] + 1)]
        raw = np.asarray([float(r["raw_RUL"]) for r in engines])
        cycles = [int(r["last_cycle"]) for r in engines]
        values = np.asarray([[float(r[a]) for a in arms] for r in engines])
        if (
            not np.isfinite(raw).all()
            or np.any(raw < 0)
            or not np.isfinite(values).all()
            or min(cycles) < 1
            or sum(cycles) != expected["observations"]
        ):
            raise ValueError(
                f"{subset} invalid endpoint labels, cycles or predictions."
            )
        check_official_labels(raw, subset, manifest, official_data)
        maximum = 0.0
        for cap in CAPS:
            labels = raw if cap == "raw" else np.minimum(raw, int(cap))
            measured = np.sqrt(np.mean((values - labels[:, None]) ** 2, axis=0))
            maximum = max(
                maximum,
                compare_scores(
                    measured, scores, headline, subset, "endpoint", cap, arms
                ),
            )
        checks[subset] = {
            "engines": len(engines),
            "verified_endpoint_RMSEs": len(arms) * len(CAPS),
            "maximum_absolute_difference": maximum,
        }
    return checks


def verify(archive, official_data=None):
    checks = {}
    with ZipFile(archive) as zipped:
        scores, headline = reported_tables(zipped.read)
        manifest = json.loads(zipped.read("experiment_code/dataset_manifest.json"))
        for subset in SUBSETS:
            prefix = "evidence/" + subset + "/"
            proof = json.loads(zipped.read(prefix + "evidence.json"))
            contents = zipped.read(prefix + "forecasts.npz")
            if hashlib.sha256(contents).hexdigest() != proof["compact_forecast_sha256"]:
                raise ValueError(f"{subset} forecast checksum differs.")
            with np.load(io.BytesIO(contents), allow_pickle=False) as data:
                if str(data["subset"]) != subset or proof["subset"] != subset:
                    raise ValueError(f"{subset} forecast identity differs.")
                arms = data["arms"].tolist()
                lengths = data["lengths"]
                raw = data["official_endpoint_RUL"]
                means = data["all_cycle_ensemble_mean"]
                members = data["endpoint_members"]
                np.testing.assert_array_equal(data["seeds"], np.arange(7, 37))
                np.testing.assert_array_equal(
                    data["engine_ids"],
                    np.arange(1, manifest[subset]["test"]["units"] + 1),
                )
            if (
                len(arms) != len(ARMS)
                or set(arms) != ARMS.keys()
                or lengths.ndim != 1
                or not np.issubdtype(lengths.dtype, np.integer)
                or np.any(lengths <= 0)
                or raw.shape != lengths.shape
                or len(raw) != manifest[subset]["test"]["units"]
                or int(lengths.sum()) != manifest[subset]["test"]["observations"]
                or means.shape != (int(lengths.sum()), len(arms))
                or members.shape != (len(raw), len(arms), 30)
                or not all(np.isfinite(a).all() for a in (raw, means, members))
                or np.any(raw < 0)
            ):
                raise ValueError(
                    f"{subset} invalid forecast grid, labels or model values."
                )
            lengths = lengths.astype(np.int64)
            check_official_labels(raw, subset, manifest, official_data)
            ends = lengths.cumsum() - 1
            starts = np.r_[0, ends[:-1] + 1]
            endpoint = members.mean(axis=2, dtype=np.float64)
            np.testing.assert_array_equal(endpoint, means[ends])
            prefix_truth = (
                np.repeat(raw, lengths)
                + np.repeat(ends, lengths)
                - np.arange(len(means))
            )
            maximum = 0.0
            count = 0
            for cap in CAPS:
                y = prefix_truth if cap == "raw" else np.minimum(prefix_truth, int(cap))
                squared = (means - y[:, None]) ** 2
                by_engine = [
                    squared[a : b + 1].mean(axis=0)
                    for a, b in zip(starts, ends, strict=True)
                ]
                empirical = {
                    "endpoint": np.sqrt(squared[ends].mean(axis=0)),
                    "all_cycles_equal_engine": np.sqrt(np.mean(by_engine, axis=0)),
                    "all_cycles_pooled": np.sqrt(squared.mean(axis=0)),
                }
                for scope, values in empirical.items():
                    difference = compare_scores(
                        values, scores, headline, subset, scope, cap, arms
                    )
                    maximum = max(maximum, difference)
                    count += len(arms)
            checks[subset] = {
                "engines": len(raw),
                "observed_cycles": len(means),
                "verified_RMSEs": count,
                "verified_headline_RMSEs": len(arms) * len(CAPS),
                "maximum_absolute_difference": maximum,
            }
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent,
        help="Directory of endpoint CSVs (default) or an all-cycle results ZIP",
    )
    parser.add_argument(
        "--official-data",
        type=Path,
        help="Directory containing the original RUL_FD00x.txt files.",
    )
    args = parser.parse_args()
    verify_source = verify_endpoints if args.source.is_dir() else verify
    print(json.dumps(verify_source(args.source, args.official_data), indent=2))
