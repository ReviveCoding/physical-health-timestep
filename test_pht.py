"""Tests for training-guide aggregation, causal inference, scoring, and checkpoint reuse."""

import inspect
import tempfile
import unittest
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import pht
import torch
from checkpoints import load_ensemble, read_weights
from fd001 import FEATURES, completed_training_runs, read_histories
from predict import predict_file
from score import score_file, score_predictions
from train import fit_files


def write_fleet(path, lengths):
    with path.open("w", encoding="ascii") as f:
        for engine, length in enumerate(lengths, 1):
            for cycle in range(1, length + 1):
                features = [cycle * k / 100 + engine / 5 for k in range(1, 25)]
                values = [str(engine), str(cycle), *(f"{x:.4f}" for x in features)]
                f.write(" ".join(values) + "\n")


class TestPHT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.train = cls.root / "complete_runs.txt"
        cls.test = cls.root / "observations_only.txt"
        write_fleet(cls.train, [125, 15, 17, 21, 19])
        write_fleet(cls.test, [12, 10])
        cls.config = pht.FitConfig(
            epochs=2, batch_size=3, hidden_size=4, head_size=5, dropout=0.2
        )
        cls.units = pht.prepare_units(completed_training_runs(cls.train), cls.config)
        cls.seeds = [7, 8]
        cls.models = cls.root / "run"
        fit_files(
            cls.train, cls.models, config=cls.config, seeds=cls.seeds, modes=pht.MODES
        )
        cls.model, cls.meta = load_ensemble(cls.models / "member.pt")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_confirmed_defaults_and_training_labels(self):
        d = pht.DEFAULT_CONFIG
        self.assertEqual((d.epochs, d.rul_cap, len(pht.DEFAULT_SEEDS)), (360, 120, 30))
        u = self.units[0]
        self.assertEqual(len(u.time), 125)
        self.assertEqual(u.rul[:5].tolist(), [120, 120, 120, 120, 120])
        self.assertEqual(u.rul[-1].item(), 0)
        self.assertEqual(u.sensors.shape, (125, len(FEATURES)))
        self.assertEqual(
            [v.unit_id for v in pht.reference_units(self.units, 0.4)], ["1", "4"]
        )

    def test_existing_single_member_api_matches_the_same_ensemble_member(self):
        torch.manual_seed(self.seeds[0])
        cfg = self.config
        single = pht.fit_pht(
            self.units,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            lr=cfg.lr,
            hidden_size=cfg.hidden_size,
            head_size=cfg.head_size,
            dropout=cfg.dropout,
        )
        restored = pht.PHTModel(
            len(FEATURES), cfg.hidden_size, cfg.head_size, cfg.dropout
        )
        restored.load_state_dict(single.state_dict())
        restored.eval()
        t, x = read_histories(self.test)[1]
        with torch.inference_mode():
            expected = self.model.member_outputs(t, x)[0]
            torch.testing.assert_close(restored(t, x).rul, expected.rul, rtol=0, atol=0)
            torch.testing.assert_close(
                single.estimate_pht(t, x), expected.pht, rtol=0, atol=0
            )
            torch.testing.assert_close(
                self.model.estimate_pht(t, x), self.model(t, x).pht, rtol=0, atol=0
            )

    def test_shared_guides_are_averaged_before_training(self):
        local = [
            read_weights(self.models / "cache" / "reference" / f"seed_{s:02d}.pt")[
                "anchors"
            ]
            for s in self.seeds
        ]
        common = (local[0].double() / 2 + local[1].double() / 2).float()
        self.assertFalse(torch.equal(local[0], local[1]))
        for mode, expected in [("member", local), ("shared", [common, common])]:
            with (
                self.subTest(mode=mode),
                patch("pht.fit_predictor", wraps=pht.fit_predictor) as capture,
            ):
                fresh = pht.fit_ensemble(
                    self.units, config=self.config, mode=mode, seeds=self.seeds
                )
                for call, anchor in zip(capture.call_args_list, expected, strict=True):
                    torch.testing.assert_close(call.args[3], anchor, rtol=0, atol=0)
                deployed, _ = load_ensemble(self.models / (mode + ".pt"))
                t, x = read_histories(self.test)[1]
                torch.testing.assert_close(
                    fresh(t, x).rul, deployed(t, x).rul, rtol=0, atol=0
                )

    def test_time_alignment_and_prefix_invariance(self):
        t = torch.tensor([2, 5, 10])
        torch.testing.assert_close(
            pht.align_timeline(t, torch.tensor(24.0)), torch.tensor([16.0, 19.0, 24.0])
        )
        time, x = read_histories(self.test)[1]
        changed = x.clone()
        changed[7:] = float("nan")
        original = self.model(time[:7], x[:7])
        after = self.model(time, changed, 7)
        torch.testing.assert_close(original.pht, after.pht, rtol=0, atol=0)
        torch.testing.assert_close(original.rul, after.rul, rtol=0, atol=0)
        self.assertNotIn("rul", inspect.signature(self.model.forward).parameters)
        self.assertTrue(
            all("reference_clock" not in k for k in self.model.state_dict())
        )
        self.assertEqual(original.pht.numel(), 7)

    def test_predict_without_labels_and_score_later(self):
        out = self.root / "blind.json"
        record = predict_file(self.models / "member.pt", self.test, out)
        frozen = out.read_bytes()
        self.assertEqual([r["engine_id"] for r in record["engines"]], [1, 2])
        self.assertEqual(len(record["engines"][0]["member_rul"]), len(self.seeds))
        for row in record["engines"]:
            self.assertEqual(fmean(row["member_rul"]), row["mean_rul"])
        labels = self.root / "endpoint_labels.txt"
        labels.write_text("145\n42\n")
        sc = score_file(out, labels, self.root / "scores.json")
        self.assertEqual(sc["labels_above_cap"], 1)
        self.assertEqual(frozen, out.read_bytes())

    def test_future_rows_ignored_by_single_engine_file_prediction(self):
        one = self.root / "prefix.json"
        obs = self.root / "future_appended.txt"
        # A single-engine request must stop reading as soon as its kth row is present.
        head = self.test.read_text().splitlines()[:7]
        obs.write_text("\n".join(head + ["not an observation"]) + "\n")
        out = predict_file(
            self.models / "shared.pt", obs, one, engine_id=1, observed_steps=7
        )
        self.assertEqual(out["engines"][0]["last_observed_cycle"], 7)
        with self.assertRaises(ValueError):
            score_predictions(out, [42])

    def test_prediction_can_exceed_cap(self):
        pred = {
            "observation_scope": "file_endpoint",
            "seeds": [7],
            "rul_cap": 120.0,
            "mode": "member",
            "fit_id": "unit-test",
            "engines": [{"engine_id": 1, "member_rul": [140.0], "mean_rul": 140.0}],
        }
        m = score_predictions(pred, [140.0])
        self.assertEqual(
            (m["primary_capped_rmse"], m["secondary_raw_rmse"]), (20.0, 0.0)
        )
        with self.assertRaises(ValueError):
            score_predictions(pred, [140.0, 80.0])

    def test_resume_requires_same_training_data(self):
        checkpoint = self.models / "cache" / "member" / "seed_07.pt"
        before = checkpoint.stat().st_mtime_ns
        fit_files(
            self.train,
            self.models,
            config=self.config,
            seeds=self.seeds,
            modes=("member",),
        )
        self.assertEqual(before, checkpoint.stat().st_mtime_ns)
        with self.assertRaises(ValueError):
            fit_files(self.test, self.models, config=self.config, seeds=self.seeds)


if __name__ == "__main__":
    unittest.main()
