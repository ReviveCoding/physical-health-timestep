"""Recompute reported RMSEs directly from the compact C-MAPSS forecast archive."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def verify(archive, official_data=None):
    checks = {}
    with ZipFile(archive) as zipped:
        rows = list(csv.DictReader(io.StringIO(zipped.read("rmse.csv").decode())))
        subsets = sorted({r["subset"] for r in rows})
        manifest = json.loads(zipped.read("experiment_code/dataset_manifest.json"))
        for subset in subsets:
            prefix = "evidence/" + subset + "/"
            proof = json.loads(zipped.read(prefix + "evidence.json"))
            contents = zipped.read(prefix + "forecasts.npz")
            if hashlib.sha256(contents).hexdigest() != proof["compact_forecast_sha256"]:
                raise ValueError(f"{subset} forecast checksum differs.")
            with np.load(io.BytesIO(contents), allow_pickle=False) as data:
                arms = data["arms"].tolist()
                lengths = data["lengths"].astype(np.int64)
                raw = data["official_endpoint_RUL"]
                means = data["all_cycle_ensemble_mean"]
                members = data["endpoint_members"]
                np.testing.assert_array_equal(data["seeds"], np.arange(7, 37))
            if official_data is not None:
                truth_file = Path(official_data) / f"RUL_{subset}.txt"
                if (
                    hashlib.sha256(truth_file.read_bytes()).hexdigest()
                    != manifest[subset]["RUL"]["sha256"]
                ):
                    raise ValueError(f"{subset} official RUL checksum differs.")
                np.testing.assert_array_equal(raw, np.loadtxt(truth_file))
            ends = lengths.cumsum() - 1
            starts = np.r_[0, ends[:-1] + 1]
            endpoint = members.mean(axis=2, dtype=np.float64)
            np.testing.assert_array_equal(endpoint, means[ends])
            if means.shape != (int(lengths.sum()), len(arms)) or members.shape != (
                len(raw),
                len(arms),
                30,
            ):
                raise ValueError(f"{subset} array dimensions differ.")
            prefix_truth = (
                np.repeat(raw, lengths)
                + np.repeat(ends, lengths)
                - np.arange(len(means))
            )
            subset_rows = [r for r in rows if r["subset"] == subset]
            scores = {(r["scope"], r["arm"]): r for r in subset_rows}
            maximum = 0.0
            count = 0
            for cap in ("120", "125", "raw"):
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
                    reported = [
                        float(scores[scope, a]["RMSE_eval_" + cap]) for a in arms
                    ]
                    np.testing.assert_allclose(values, reported, rtol=0, atol=1e-10)
                    maximum = max(maximum, float(np.max(np.abs(values - reported))))
                    count += len(arms)
            if len(scores) != len(subset_rows) or count != 117:
                raise ValueError(f"{subset} incomplete score table.")
            checks[subset] = {
                "engines": len(raw),
                "observed_cycles": len(means),
                "verified_RMSEs": count,
                "maximum_absolute_difference": maximum,
            }
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--official-data",
        type=Path,
        help="Directory containing the original RUL_FD00x.txt files.",
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.official_data), indent=2))
