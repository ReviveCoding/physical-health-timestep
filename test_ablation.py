"""Regressions for the crossed RUL target policies and causal prefix evaluation."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import ablation as study
from checkpoints import read_weights
from pht import (
    TrainingUnit,
    _SequenceRegressor,
    align_timeline,
    fit_predictor,
    fit_reference,
)
from predict_ablation import forecast
from score_ablation import scope_metrics


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_matrix_and_raw_targets(self):
        arms = study.conditions()
        self.assertEqual(len(set(arms)), 13)
        self.assertEqual(sum(f == "pht" for f, _, _ in arms[:11]), 5)
        labels = torch.tensor([0.0, 120.0, 123.0, 125.0, 240.0])
        torch.testing.assert_close(
            study.cap_targets(labels, "120"),
            torch.tensor([0.0, 120.0, 120.0, 120.0, 120.0]),
        )
        torch.testing.assert_close(
            study.cap_targets(labels, "125"),
            torch.tensor([0.0, 120.0, 123.0, 125.0, 125.0]),
        )
        self.assertIs(study.cap_targets(labels, "raw"), labels)

    def test_paired_initial_weights(self):
        device = torch.device("cpu")
        baseline = study.initialize_head(3, "sensors", 7, device)
        full = study.initialize_head(3, "lt", 7, device)
        pht = study.initialize_head(3, "pht", 7, device)
        for name, weights in full.named_parameters():
            torch.testing.assert_close(
                weights, dict(pht.named_parameters())[name], rtol=0, atol=0
            )
            shared = weights[:, :3] if name == "lstm.weight_ih_l0" else weights
            torch.testing.assert_close(
                shared, dict(baseline.named_parameters())[name], rtol=0, atol=0
            )

    def test_legacy_parity_and_independent_caps(self):
        config = replace(
            study.CONFIG, epochs=2, batch_size=3, hidden_size=5, head_size=7
        )
        generator = torch.Generator().manual_seed(45)
        units = []
        for i, n in enumerate((5, 7, 8, 6, 9)):
            times = torch.arange(n) * 32
            x = torch.randn(n, 3, generator=generator)
            units.append(
                TrainingUnit(str(i + 1), times, x, (times[-1] - times).float())
            )
        seed = 7
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(study, "CONFIG", config),
            patch.object(study, "training_units", return_value=units),
        ):
            out = Path(tmp)
            for cap in ("raw", "125"):
                study.train_clock(out, out, "FD001", cap, seed, "cpu")
            raw = read_weights(study.clock_file(out, "FD001", "raw", seed))
            limited = read_weights(study.clock_file(out, "FD001", "125", seed))
            self.assertTrue(
                torch.equal(raw["after_g"]["cpu"], limited["after_g"]["cpu"])
            )
            self.assertFalse(torch.equal(raw["anchors"], limited["anchors"]))
            capped_units = [replace(u, rul=u.rul.clamp(max=125)) for u in units]
            ref = fit_reference(capped_units, config, seed)
            original = fit_predictor(capped_units, config, ref, ref["anchors"])
            for key, value in original.sensor_clock.state_dict().items():
                torch.testing.assert_close(value, limited["clock"][key], rtol=0, atol=0)
            for cap in ("raw", "125"):
                study.train_member(out, out, "FD001", "pht", "125", cap, seed, "cpu")
            state = study.load_member(out, "FD001", "pht", "125", "125", seed, "cpu")
            for key, value in original.rul_network.state_dict().items():
                torch.testing.assert_close(value, state[key], rtol=0, atol=0)
            raw_h = study.load_member(out, "FD001", "pht", "125", "raw", seed, "cpu")
            self.assertGreater(raw_h["target_mean"].item(), state["target_mean"].item())

    def test_prefix_predictions_match_online_calls(self):
        torch.manual_seed(33)
        clock = _SequenceRegressor(3, 4, 5, 0.5).eval()
        head = _SequenceRegressor(4, 4, 5, 0.5).eval()
        t = torch.tensor([1, 5, 8, 9, 15, 18, 22])
        x = torch.randn(7, 3)
        for feature in ("pht", "lt", "sensors"):
            model = (
                head
                if feature != "sensors"
                else _SequenceRegressor(3, 4, 5, 0.5).eval()
            )
            observed = forecast(t, x, feature, clock, model, True, block_size=2)
            online = []
            with torch.no_grad():
                for k in range(1, len(t) + 1):
                    if feature == "pht":
                        guide = align_timeline(t[:k], clock(x[:k])[-1])
                        inputs = torch.column_stack((x[:k], guide))
                    elif feature == "lt":
                        inputs = torch.column_stack((x[:k], t[:k]))
                    else:
                        inputs = x[:k]
                    online.append(model(inputs)[-1])
            torch.testing.assert_close(
                observed, torch.stack(online), rtol=1e-6, atol=1e-6
            )
            perturbed = x.clone()
            perturbed[4:] += 500
            torch.testing.assert_close(
                forecast(t, perturbed, feature, clock, model, True)[:4],
                observed[:4],
                atol=1e-6,
                rtol=1e-6,
            )

    def test_cluster_weighting_and_bootstrap_pairing(self):
        lengths = np.array([1, 3])
        losses = np.array([[4.0, 9.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        counts = np.array([[1.0, 1.0], [0.0, 2.0], [2.0, 0.0]])
        balanced, boot = scope_metrics(
            losses, lengths, counts, "all_cycles_equal_engine"
        )
        np.testing.assert_allclose(balanced, np.sqrt([2.0, 4.5]))
        np.testing.assert_allclose(boot[2], [2.0, 3.0])
        pooled, _ = scope_metrics(losses, lengths, counts, "all_cycles_pooled")
        np.testing.assert_allclose(pooled, np.sqrt([1.0, 2.25]))


if __name__ == "__main__":
    unittest.main()
