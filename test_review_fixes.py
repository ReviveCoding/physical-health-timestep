"""Regressions for cached forecasts, partial scoring, archive verification and replay options."""

import csv
import hashlib
import io
import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

import ablation as study
from checkpoints import FORMAT, read_weights, write_weights
from cmapss import feature_schema
from comparison_results import verify_results as verifier
from pht import FitConfig, PHTPredictor, _SequenceRegressor
from predict_ablation import forecast, predict_arm
from run_cmapss import main as run_cmapss
from score_ablation import check_released_endpoints, read_forecasts
from score_tables import TABLES, locked_results, publish_scores


def csv_bytes(rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def write_observations(directory):
    path = directory / "test_FD001.txt"
    path.write_text(
        "".join(" ".join(map(str, [1, cycle, *range(24)])) + "\n" for cycle in (1, 2))
    )
    return path


class ForecastTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.subset = "FD001"
        self.arm = ("pht", "raw", "120")
        self.test_file = write_observations(self.root)
        self.protocol = {"refit_published": True, "backend": {"device": "cpu"}}
        (self.root / "protocol.json").write_text(json.dumps(self.protocol))
        for mock in (
            patch.object(study, "DEFAULT_SEEDS", (7, 22)),
            patch.object(study, "checked_data", return_value=self.test_file),
        ):
            mock.start()
            self.addCleanup(mock.stop)
        for seed in study.DEFAULT_SEEDS:
            common = dict(
                protocol=study.PROTOCOL,
                subset=self.subset,
                seed=seed,
                epochs=study.CONFIG.epochs,
                backend="cpu",
                f_cap="raw",
            )
            clock = _SequenceRegressor(17, 35, 50, 0.5)
            head = _SequenceRegressor(18, 35, 50, 0.5)
            write_weights(
                study.clock_file(self.root, self.subset, "raw", seed),
                dict(common, clock=clock.state_dict(), anchors=torch.zeros(1)),
            )
            write_weights(
                study.member_file(self.root, self.subset, *self.arm, seed),
                dict(common, head=head.state_dict(), h_cap="120", feature="pht"),
            )

    def predict(self, device="cpu"):
        return predict_arm(
            self.root, self.root, self.subset, self.arm, "cpu", device, "endpoints"
        )

    def read(self):
        return read_forecasts(
            self.root,
            self.subset,
            self.arm,
            "endpoints",
            self.protocol,
            hashlib.sha256(self.test_file.read_bytes()).hexdigest(),
            np.array([2]),
        )[0]

    def test_reuses_matching_weights_and_rebuilds_changed_head_or_clock(self):
        path = self.predict()
        old = self.read()
        with patch(
            "predict_ablation.forecast",
            side_effect=AssertionError("unexpected inference"),
        ):
            self.assertEqual(self.predict(), path)
        h = study.member_file(self.root, self.subset, *self.arm, 22)
        record = read_weights(h)
        record["head"]["target_mean"].add_(30)
        write_weights(h, record)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.read()
        self.predict()
        current = self.read()
        np.testing.assert_array_equal(current[:, 0], old[:, 0])
        np.testing.assert_allclose(current[:, 1] - old[:, 1], 30, atol=1e-5)
        g = study.clock_file(self.root, self.subset, "raw", 7)
        record = read_weights(g)
        record["clock"]["target_mean"].add_(25)
        write_weights(g, record)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.read()
        with patch("predict_ablation.forecast", wraps=forecast) as calls:
            self.predict()
            self.assertEqual(calls.call_count, 2)

    def test_released_reference_compares_matching_devices(self):
        ref = self.root / "control.json"
        ref.write_text(json.dumps({"engines": [{"member_rul": [10.0, 20.0]}]}))
        values = np.array([[10.0026, 20.0]], dtype=np.float32)
        with patch.object(study, "released_file", return_value=ref):
            with self.assertRaisesRegex(ValueError, "Released reference replay failed"):
                check_released_endpoints("FD001", values, "cpu", False)
            error, check = check_released_endpoints("FD001", values, "cuda:0", False)
            self.assertGreater(error, 0.002)
            self.assertFalse(check["same_device_weight_replay"])

    def test_rebuilds_legacy_damaged_and_wrong_inference_files(self):
        path = self.predict()
        original = self.read()
        with np.load(path) as data:
            saved = dict(data)
        wrong = dict(
            saved,
            inference="cuda:0",
            inference_runtime=json.dumps({"device": "cuda:0"}),
        )
        for contents in (
            {"forecasts": original},
            wrong,
            dict(saved, forecasts=original + 1),
        ):
            with self.subTest(keys=list(contents)):
                np.savez(path, **contents)
                with patch("predict_ablation.forecast", wraps=forecast) as calls:
                    self.predict()
                    self.assertEqual(calls.call_count, 2)
                np.testing.assert_array_equal(self.read(), original)
        path.write_bytes(b"truncated")
        self.predict()
        np.testing.assert_array_equal(self.read(), original)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_cpu_to_cuda_cache_switch(self):
        path = self.predict()
        cpu = self.read()
        self.predict("cuda:0")
        with np.load(path) as cache:
            self.assertEqual(str(cache["inference"]), "cuda:0")
            np.testing.assert_allclose(cache["forecasts"], cpu, rtol=1e-5, atol=1e-5)
        self.predict("cpu")
        np.testing.assert_array_equal(self.read(), cpu)


class ScoreTableTests(unittest.TestCase):
    def submit(self, root, subset, scope, identity="weights", endpoint=7):
        scopes = ["endpoint"] if scope == "endpoints" else list(verifier.SCOPES)
        tables = {}
        for name in TABLES:
            if name in ("endpoint_predictions.csv", "endpoint_subgroups.csv"):
                tables[name] = [dict(subset=subset, value=endpoint)]
            else:
                tables[name] = [
                    dict(subset=subset, scope=s, value=endpoint) for s in scopes
                ]
        publish_scores(
            root,
            tables,
            {"bootstrap_seed": 5},
            {subset: {"scope": scope, "forecast_model_set": identity}},
        )

    def test_subsets_scopes_and_transaction_recovery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.submit(root, "FD001", "all_cycles")
            self.submit(root, "FD003", "endpoints")
            self.submit(root, "FD001", "endpoints")
            with (root / "rmse.csv").open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(
                [(r["subset"], r["scope"]) for r in rows],
                [("FD001", s) for s in verifier.SCOPES] + [("FD003", "endpoint")],
            )
            status = json.loads((root / "verification.json").read_text())
            self.assertEqual(status["scope"], "mixed")
            with self.assertRaisesRegex(ValueError, "Rescore all_cycles"):
                self.submit(root, "FD001", "endpoints", "different")
            replace = Path.replace

            def interrupted(path, target):
                if (
                    path.name == "endpoint_predictions.csv"
                    and path.parent.name == ".score-pending"
                ):
                    raise OSError("simulated interruption")
                return replace(path, target)

            with patch.object(Path, "replace", interrupted), self.assertRaises(OSError):
                self.submit(root, "FD003", "all_cycles", endpoint=9)
            with locked_results(root):
                self.assertFalse((root / ".score-pending").exists())
                status = json.loads((root / "verification.json").read_text())
                self.assertEqual(status["scope"], "all_cycles")
                with (root / "rmse.csv").open() as f:
                    self.assertEqual(
                        [r["value"] for r in csv.DictReader(f)], ["7"] * 3 + ["9"] * 3
                    )


class ArchiveTests(unittest.TestCase):
    def test_checkout_endpoint_scores_and_prediction_integrity(self):
        source = Path(verifier.__file__).parent
        result = verifier.verify_endpoints(source)
        self.assertEqual(sum(r["engines"] for r in result.values()), 707)
        self.assertEqual(
            sum(r["verified_endpoint_RMSEs"] for r in result.values()), 156
        )
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ("rmse.csv", "PHT_Timestep_RUL_Endpoint_RMSE.csv"):
                (directory / name).write_bytes((source / name).read_bytes())
            name = "endpoint_predictions.csv"
            with (source / name).open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            arm = "pht-f120-h120"
            first = {**rows[0], arm: str(float(rows[0][arm]) + 100)}
            (directory / name).write_bytes(csv_bytes([first, *rows[1:]]))
            with self.assertRaises(AssertionError):
                verifier.verify_endpoints(directory)
            (directory / name).write_bytes(csv_bytes([*rows, rows[0]]))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                verifier.verify_endpoints(directory)

    def test_headline_and_full_subset_grid(self):
        arms = sorted(verifier.ARMS)
        long = [
            dict(
                subset=s,
                scope=scope,
                arm=a,
                RMSE_eval_120=0,
                RMSE_eval_125=0,
                RMSE_eval_raw=0,
            )
            for s in verifier.SUBSETS
            for scope in verifier.SCOPES
            for a in arms
        ]
        wide = [
            dict(
                condition=a,
                **dict(
                    zip(
                        ("timestep", "PHT_train_RUL", "final_train_RUL", "study_set"),
                        verifier.ARMS[a],
                        strict=True,
                    )
                ),
                **{f"{s}_eval_{c}": 0 for s in verifier.SUBSETS for c in verifier.CAPS},
            )
            for a in arms
        ]
        evidence = {}
        for s in verifier.SUBSETS:
            buf = io.BytesIO()
            np.savez(
                buf,
                subset=s,
                arms=arms,
                lengths=[2],
                seeds=np.arange(7, 37),
                engine_ids=[1],
                official_endpoint_RUL=np.array([1]),
                all_cycle_ensemble_mean=np.tile([[2], [1]], (1, len(arms))),
                endpoint_members=np.ones((1, len(arms), 30)),
            )
            evidence[f"evidence/{s}/forecasts.npz"] = buf.getvalue()
            evidence[f"evidence/{s}/evidence.json"] = json.dumps(
                {
                    "subset": s,
                    "compact_forecast_sha256": hashlib.sha256(
                        buf.getvalue()
                    ).hexdigest(),
                }
            )
        evidence["experiment_code/dataset_manifest.json"] = json.dumps(
            {s: {"test": {"units": 1, "observations": 2}} for s in verifier.SUBSETS}
        )
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "archive.zip"

            def save(rows, shown):
                with ZipFile(archive, "w") as z:
                    for k, v in evidence.items():
                        z.writestr(k, v)
                    z.writestr("rmse.csv", csv_bytes(rows))
                    z.writestr("PHT_Timestep_RUL_Endpoint_RMSE.csv", csv_bytes(shown))

            save(long, wide)
            self.assertEqual(
                sum(
                    x["verified_headline_RMSEs"]
                    for x in verifier.verify(archive).values()
                ),
                156,
            )
            for rows in ([r for r in long if r["subset"] != "FD004"], long + [long[0]]):
                save(rows, wide)
                with self.assertRaises(ValueError):
                    verifier.verify(archive)
            for wrong in (
                [dict(wide[0], FD001_eval_120=99), *wide[1:]],
                [dict(wide[0], timestep="wrong"), *wide[1:]],
                wide[1:],
            ):
                save(long, wrong)
                with self.assertRaises((ValueError, AssertionError)):
                    verifier.verify(archive)


class ReplayTests(unittest.TestCase):
    def test_explicit_replay_arguments_and_checkpoint_defaults(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_observations(root)
            (root / "RUL_FD001.txt").write_text("10\n")
            cfg = FitConfig(epochs=2, hidden_size=4, head_size=5)
            features = feature_schema("FD001")[0]
            state = PHTPredictor(len(features), cfg).state_dict()
            record = dict(
                format=FORMAT,
                subset="FD001",
                features=list(features),
                config=asdict(cfg),
                mode="member",
                seeds=[22, 23],
                fit_id="fixture",
                members=[state, state],
            )
            model = root / "models/FD001/member.pt"
            write_weights(model, record)

            def run(out, *args):
                argv = [
                    "run_cmapss",
                    str(root),
                    str(root / "models"),
                    "--subsets",
                    "FD001",
                    "--modes",
                    "member",
                    "--evaluate-only",
                    "--device",
                    "cpu",
                    "--results-dir",
                    str(root / out),
                    *args,
                ]
                with patch.object(sys, "argv", argv):
                    run_cmapss()

            run("defaults")
            run("matching", "--epochs", "2", "--members", "2", "--seed-start", "22")
            for flag, value in (
                ("--epochs", "1"),
                ("--seed-start", "999"),
                ("--members", "1"),
            ):
                with (
                    self.subTest(flag=flag),
                    self.assertRaisesRegex(ValueError, "mismatch"),
                ):
                    run("wrong", flag, value)
            self.assertFalse((root / "wrong").exists())
            for out in ("defaults", "matching"):
                row = json.loads(
                    (root / out / "FD001/predictions_member.json").read_text()
                )
                self.assertEqual(row["seeds"], [22, 23])


if __name__ == "__main__":
    unittest.main()
