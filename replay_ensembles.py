"""Verify, score and compare the C-MAPSS ensembles."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

from predict import predict_file
from score import score_file

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT, help="Folder containing runs/")
    parser.add_argument("--sweep", action="store_true", help="Score the six selected reference fractions")
    args = parser.parse_args()
    if args.sweep:
        replay_sweep(args)
        return
    with (ROOT / "PHT_CMAPSS_RMSE.csv").open() as f:
        reference = {(r["subset"], r["mode"]): float(r["endpoint_capped_rmse"])
                     for r in csv.DictReader(f)}
    entries = (ROOT / "ensembles.sha256").read_text().splitlines()
    if len(entries) != 8 or len(reference) != 8:
        raise ValueError("Incomplete checkpoint inventory")
    args.output.mkdir(parents=True, exist_ok=False)
    for line in entries:
        digest, name = line.split()
        source = args.weights / name
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {name}")
        subset, mode = source.parent.name, source.stem
        predictions = args.output / f"{subset}-{mode}.json"
        predict_file(source, args.data / f"test_{subset}.txt", predictions, device="cpu",
                     expected_rul_cap=120, expected_fit={"members": 30, "mode": mode})
        score = score_file(predictions, args.data / f"RUL_{subset}.txt",
                           args.output / f"{subset}-{mode}-scores.json")
        rmse = score["primary_capped_rmse"]
        delta = rmse - reference.pop((subset, mode))
        print(f"{subset} {mode:6s} RMSE {rmse:.7f}  difference {delta:+.8f}", flush=True)
        if abs(delta) > 0.001:
            raise ValueError("RMSE difference exceeds 0.001 cycles")


def replay_sweep(args):
    args.output.mkdir(parents=True, exist_ok=False)
    with (ROOT / "sweep.csv").open() as f:
        for row in csv.DictReader(f):
            subset = row["subset"]
            source = args.weights / row["file"]
            if sha256(source.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Digest mismatch for {source}")
            pred = args.output / (source.stem + ".json")
            predict_file(source, args.data / f"test_{subset}.txt", pred, device="cpu",
                         expected_rul_cap=120, expected_fit={"seeds": tuple(range(7, 17)),
                         "reference_fraction": int(row["percent"]) / 100, "mode": "member"})
            score = score_file(pred, args.data / f"RUL_{subset}.txt",
                               args.output / (source.stem + "-scores.json"))
            for key in ("primary_capped_rmse", "mean_individual_capped_rmse"):
                observed = score[key]
                diff = observed - float(row[key])
                print(f"{source.stem} {key} {observed:.7f}  difference {diff:+.8f}", flush=True)
                if abs(diff) > 0.001:
                    raise ValueError("RMSE difference exceeds 0.001 cycles")


if __name__ == "__main__":
    main()
