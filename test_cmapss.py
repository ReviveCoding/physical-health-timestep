"""Regression tests for subset-specific columns, common RUL cap and device handling."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from checkpoints import load_ensemble
from cmapss import PAPER_RUL_CAP, SUBSETS, feature_schema, select_subset
from devices import resolve_device
from fd001 import completed_training_runs
from pht import DEFAULT_CONFIG, FitConfig, prepare_units
from predict import predict_file
from run_cmapss import run_subset
from score import score_file
from test_pht import write_fleet
from verify_cuda import verify_cuda
from verify_weights import verify_weights


class TestCMAPSS(unittest.TestCase):
    def test_column_order_and_common_rul_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            for subset in SUBSETS:
                path = Path(tmp) / f"train_{subset}.txt"
                write_fleet(path, [131])
                names, columns = feature_schema(subset)
                run = prepare_units(completed_training_runs(path), DEFAULT_CONFIG)[0]
                row = list(map(float, path.read_text().splitlines()[0].split()))
                self.assertEqual(len(names), 17 if subset in ("FD001", "FD003") else 24)
                self.assertEqual(run.sensors.shape, (131, len(names)))
                torch.testing.assert_close(
                    run.sensors[0], torch.tensor([row[i] for i in columns])
                )
                torch.testing.assert_close(
                    run.rul, torch.arange(130, -1, -1).float().clamp(max=120)
                )
                self.assertEqual(DEFAULT_CONFIG.rul_cap, PAPER_RUL_CAP)
                self.assertEqual(PAPER_RUL_CAP, 120)
        self.assertEqual(feature_schema("FD002")[1], tuple(range(2, 26)))
        self.assertEqual(feature_schema("FD003"), feature_schema("FD001"))

    def test_filename_and_device_errors(self):
        self.assertEqual(select_subset("test_FD004.txt"), "FD004")
        with self.assertRaises(ValueError):
            select_subset("test_FD004.txt", "FD002")
        with self.assertRaises(ValueError):
            select_subset("test_FD009.txt")
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(str(resolve_device("auto")), "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                resolve_device("cuda")
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.current_device", return_value=0),
        ):
            self.assertEqual(str(resolve_device("auto")), "cuda:0")
            with self.assertRaises(ValueError):
                resolve_device("cuda:1")

    def test_replay_rejects_cross_subset_even_when_dimensions_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            write_fleet(base / "train_FD002.txt", [131, 140, 26, 34, 99])
            for name in ("test_FD002.txt", "test_FD004.txt"):
                write_fleet(base / name, [8, 11])
            for name in ("RUL_FD002.txt", "RUL_FD004.txt"):
                (base / name).write_text("168\n31\n", encoding="ascii")
            root = base / "trained"
            run_subset(
                base,
                root,
                "FD002",
                modes=("member", "shared"),
                device="cpu",
                workers=1,
                config=FitConfig(epochs=1, hidden_size=4, head_size=5),
                seeds=[7],
            )
            folder = root / "FD002"
            record = json.loads((folder / "scores_member.json").read_text())
            self.assertEqual(
                (record["rul_cap"], record["labels_above_cap"], record["subset"]),
                (120, 1, "FD002"),
            )
            with self.assertRaisesRegex(ValueError, "RUL cap"):
                run_subset(
                    base,
                    root,
                    "FD002",
                    modes=("member",),
                    device="cpu",
                    workers=1,
                    config=FitConfig(rul_cap=115),
                    seeds=[7],
                    evaluate_only=True,
                    results_root=base / "incompatible_replay",
                )
            self.assertFalse((base / "incompatible_replay").exists())
            custom = base / "observations.txt"
            custom.write_bytes((base / "test_FD002.txt").read_bytes())
            replay = verify_weights(folder, folder, custom)
            for mode in ("member", "shared"):
                self.assertEqual(replay[mode]["replayed_member_predictions"], 2)
            _, meta = load_ensemble(folder / "shared.pt")
            self.assertEqual(
                (meta["subset"], meta["training"]["device"]), ("FD002", "cpu")
            )
            with self.assertRaises(ValueError):
                predict_file(
                    folder / "shared.pt", base / "test_FD004.txt", base / "bad.json"
                )
            with self.assertRaises(ValueError):
                score_file(
                    folder / "predictions_member.json",
                    base / "RUL_FD004.txt",
                    base / "bad.json",
                )

    @unittest.skipUnless(torch.cuda.is_available(), "Requires a real CUDA GPU")
    def test_real_cuda_training_portability_and_prefix(self):
        report = verify_cuda("cuda")
        for mode in ("member", "shared"):
            self.assertTrue(report["modes"][mode]["cuda_training_and_inference"])


if __name__ == "__main__":
    unittest.main()
