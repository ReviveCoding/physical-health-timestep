"""The base PHT and external ensembles share training knobs and independent run identities."""

import argparse
import json
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch

import ablation
import ensemble
import pht
from checkpoints import SINGLE_FORMAT, load_model, read_weights
from fd001 import completed_training_runs
from pht_config import DEFAULT_CONFIG, FitConfig, add_fit_arguments, fit_overrides
from run_cmapss import main as run_cmapss
from test_pht import write_fleet
from train import fit_files
from train import main as train_single
from train_ensemble import main as train_ensemble
from verify_weights import verify_weights


class TestSingleConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.train = self.root / "train_FD001.txt"
        write_fleet(self.train, [11, 12, 13, 14, 15])
        write_fleet(self.root / "test_FD001.txt", [6, 8])
        (self.root / "RUL_FD001.txt").write_text("160\n22\n")
        self.cfg = FitConfig(
            epochs=2,
            epochs_f=1,
            epochs_g=3,
            epochs_h=2,
            reference_fraction=0.6,
            rul_cap=9,
            hidden_size=4,
            head_size=6,
            num_layers=2,
            lstm_dropout=0.1,
            dropout=0.25,
            batch_size=3,
            optimizer="adamw",
            lr=0.005,
            beta1=0.8,
            beta2=0.95,
            eps=1e-6,
            weight_decay=0.03,
        )
        self.flags = []
        for key, value in asdict(self.cfg).items():
            self.flags += ["--" + key.replace("_", "-"), str(value)]

    def cli(self, entry, args):
        with patch.object(sys, "argv", [entry.__module__, *map(str, args)]):
            entry()

    def test_config_defaults_validation_and_reference_fraction(self):
        parser = argparse.ArgumentParser()
        add_fit_arguments(parser)
        self.assertEqual(fit_overrides(parser.parse_args([])), {})
        self.assertEqual(
            FitConfig(**fit_overrides(parser.parse_args(self.flags))), self.cfg
        )
        self.assertEqual(
            (DEFAULT_CONFIG.reference_fraction, DEFAULT_CONFIG.rul_cap), (0.4, 120)
        )
        self.assertEqual([DEFAULT_CONFIG.stage_epochs(s) for s in "fgh"], [360] * 3)
        for key, bad in [
            ("reference_fraction", 0),
            ("reference_fraction", 1.1),
            ("rul_cap", 0),
            ("lr", float("nan")),
            ("dropout", 1),
            ("epochs_f", 1.2),
            ("batch_size", True),
            ("beta1", 1),
            ("eps", 0),
            ("weight_decay", -1),
            ("lstm_dropout", 0.2),
            ("optimizer", "bogus"),
        ]:
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                replace(DEFAULT_CONFIG, **{key: bad})
        u = completed_training_runs(self.train)[0]
        self.assertEqual(
            len(
                pht.reference_units(
                    [replace(u, unit_id=str(i)) for i in range(100)], 0.58
                )
            ),
            58,
        )

    def test_all_stage_options_reach_optimizer_and_reference(self):
        rows = completed_training_runs(self.train)
        with (
            patch("pht._fit_stage", wraps=pht._fit_stage) as stages,
            patch("torch.optim.AdamW", wraps=torch.optim.AdamW) as opt,
        ):
            model = pht.fit_pht(rows, config=self.cfg, seed=13)
        self.assertEqual([c.args[3] for c in stages.call_args_list], [1, 3, 2])
        self.assertEqual([len(c.args[1]) for c in stages.call_args_list], [3, 5, 5])
        for call in stages.call_args_list:
            self.assertEqual(call.args[4:6], (3, 0.005))
            net = call.args[0]
            self.assertEqual(
                (net.lstm.num_layers, net.lstm.hidden_size, net.lstm.dropout),
                (2, 4, 0.1),
            )
            self.assertEqual((net.head[0].out_features, net.head[1].p), (6, 0.25))
        for call in opt.call_args_list:
            self.assertEqual(
                call.kwargs,
                dict(lr=0.005, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.03),
            )
        self.assertEqual(opt.call_count, 3)
        self.assertEqual(
            max(x[:, -1].max().item() for x in stages.call_args_list[0].args[1]), 9
        )
        self.assertEqual(
            max(y.max().item() for y in stages.call_args_list[2].args[2]), 9
        )
        self.assertFalse(model.training)

    def test_default_entry_does_not_need_ensemble_and_raw_scores_roundtrip(self):
        path = self.root / "run"
        # Blocking optional imports proves training and deployment need only the base.
        with patch.dict(sys.modules, {"ensemble": None, "train_ensemble": None}):
            self.cli(
                run_cmapss,
                [
                    self.root,
                    path,
                    "--subsets",
                    "FD001",
                    "--device",
                    "cpu",
                    "--epochs",
                    "1",
                    "--rul-cap",
                    "none",
                    "--reference-fraction",
                    ".6",
                    "--seed",
                    "11",
                ],
            )
            folder = path / "FD001"
            record = read_weights(folder / "single.pt")
            self.assertEqual(
                (record["format"], record["seed"], record["config"]["rul_cap"]),
                (SINGLE_FORMAT, 11, None),
            )
            self.assertFalse({"members", "seeds"} & record.keys())
            self.assertFalse(
                (folder / "member.pt").exists() or (folder / "cache").exists()
            )
            self.assertFalse(
                any(k.startswith("reference_clock.") for k in record["parameters"])
            )
            anchors = json.loads((folder / "training_anchors.json").read_text())
            self.assertEqual(len(anchors["reference_unit_ids"]), 3)
            preds = json.loads((folder / "predictions_single.json").read_text())
            self.assertIn("rul", preds["engines"][0])
            self.assertNotIn("member_rul", preds["engines"][0])
            scores = json.loads((folder / "scores_single.json").read_text())
            self.assertEqual(
                scores["primary_capped_rmse"], scores["secondary_raw_rmse"]
            )
            self.assertTrue(
                verify_weights(folder, folder, self.root / "test_FD001.txt")["single"][
                    "same_pht_and_rul_after_future_suffix_changed"
                ]
            )
            self.cli(
                run_cmapss,
                [
                    self.root,
                    path,
                    "--subsets",
                    "FD001",
                    "--evaluate-only",
                    "--rul-cap",
                    "none",
                ],
            )
            for flag, value in [
                ("--hidden-size", "2"),
                ("--reference-fraction", "0.4"),
                ("--rul-cap", "120"),
            ]:
                with self.subTest(flag=flag), self.assertRaises(ValueError):
                    self.cli(
                        run_cmapss,
                        [
                            self.root,
                            path,
                            "--subsets",
                            "FD001",
                            "--evaluate-only",
                            flag,
                            value,
                        ],
                    )

    def test_external_ensemble_reuses_exact_single_member_and_rejects_stale_fit(self):
        one = self.root / "single"
        many = self.root / "external"
        self.cli(
            train_single,
            [self.train, one, "--seed", "13", "--device", "cpu", *self.flags],
        )
        self.cli(
            train_ensemble,
            [
                self.train,
                many,
                "--seed-start",
                "13",
                "--members",
                "2",
                "--device",
                "cpu",
                *self.flags,
            ],
        )
        solo, meta = load_model(one / "single.pt")
        group, ensemble_meta = load_model(many / "member.pt")
        self.assertIsInstance(solo, pht.PHTPredictor)
        self.assertNotIsInstance(solo, ensemble.PHTEnsemble)
        self.assertIsInstance(group, ensemble.PHTEnsemble)
        self.assertEqual(meta["config"], asdict(self.cfg))
        self.assertEqual(ensemble_meta["seeds"], [13, 14])
        for k, v in solo.state_dict().items():
            torch.testing.assert_close(
                v, group.members[0].state_dict()[k], rtol=0, atol=0
            )
        old = (one / "single.pt").stat().st_mtime_ns
        self.assertEqual(
            fit_files(self.train, one, config=self.cfg, seed=13), one / "single.pt"
        )
        self.assertEqual(old, (one / "single.pt").stat().st_mtime_ns)
        with self.assertRaisesRegex(ValueError, "configuration"):
            fit_files(self.train, one, config=replace(self.cfg, beta1=0.82), seed=13)
        with self.assertRaises(ValueError):
            fit_files(self.train, one, config=self.cfg, seeds=[13])

    def test_combine_existing_singles_without_training(self):
        cfg = replace(DEFAULT_CONFIG, epochs=1, hidden_size=3, head_size=5)
        paths = [
            fit_files(self.train, self.root / str(seed), config=cfg, seed=seed)
            for seed in (30, 31)
        ]
        with patch("pht._fit_stage", side_effect=AssertionError("unexpected training")):
            combined = ensemble.combine_checkpoints(paths, self.root / "combined.pt")
        group, meta = load_model(combined)
        unit = completed_training_runs(self.train)[0]
        with torch.inference_mode():
            value = group(unit.time, unit.sensors).rul
            expected = (
                torch.stack(
                    [load_model(path)[0](unit.time, unit.sensors).rul for path in paths]
                )
                .double()
                .mean()
            )
        self.assertEqual(meta["seeds"], [30, 31])
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            ensemble.combine_checkpoints([paths[0], paths[0]], self.root / "bad.pt")
        wrong = fit_files(
            self.train, self.root / "other", config=replace(cfg, rul_cap=125), seed=32
        )
        with self.assertRaises(ValueError):
            ensemble.combine_checkpoints([paths[0], wrong], self.root / "bad.pt")

    def test_study_reads_custom_grid_and_never_reuses_default_weights(self):
        rec = dict(
            architecture=asdict(replace(self.cfg, rul_cap=110)),
            seeds=[31],
            comparison_cap=135,
        )
        (self.root / "protocol.json").write_text(json.dumps(rec))
        study = ablation.read_settings(self.root)
        self.assertEqual(study.caps, ("raw", "110", "135"))
        self.assertEqual(study.seeds, (31,))
        self.assertEqual(len(ablation.conditions(study.caps)), 13)
        self.assertIn(("pht", "110", "raw"), ablation.conditions(study.caps))
        self.assertFalse(ablation.use_published(self.root, "cpu"))
        with self.assertRaises(ValueError):
            ablation.StudySettings.from_record(dict(rec, comparison_cap=110))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_single_cuda_training_and_cpu_reload(self):
        path = self.root / "gpu"
        cfg = replace(self.cfg, epochs=1, epochs_g=1)
        file = fit_files(self.train, path, config=cfg, seed=33, device="cuda")
        net, meta = load_model(file, device="cpu")
        self.assertTrue(meta["training"]["device"].startswith("cuda"))
        gpu, _ = load_model(file, device="cuda")
        unit = completed_training_runs(self.train)[0]
        with torch.inference_mode():
            cpu = net(unit.time, unit.sensors)
            other = gpu(unit.time, unit.sensors)
        torch.testing.assert_close(cpu.rul, other.rul.cpu(), atol=3e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
