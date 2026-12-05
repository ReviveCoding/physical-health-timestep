import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pht
import torch
from run_fd001 import read_histories


def training_units():
    runs = []
    for unit_id, cycles, offset in (
        ("A", [1, 3, 5, 9], 2),
        ("B", [2, 3, 4], 4),
        ("C", [1, 4, 7], 1),
    ):
        time = torch.tensor(cycles)
        sensors = torch.column_stack((time.float() + offset, torch.ones(len(time))))
        runs.append(pht.TrainingUnit(unit_id, time, sensors, (time[-1] - time).float()))
    return runs


class PHTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)

    def test_equation_two_preserves_gaps_and_allows_negative_origin(self):
        time = torch.tensor([2, 5, 11])
        aligned = pht.align_timeline(time, torch.tensor(7.0))
        torch.testing.assert_close(aligned, torch.tensor([-2.0, 1.0, 7.0]))
        torch.testing.assert_close(aligned.diff(), time.diff().float())
        torch.testing.assert_close(
            pht.align_timeline(time[:1], aligned[-1]), aligned[-1:]
        )

    def test_longest_reference_selection(self):
        units = training_units()
        self.assertEqual(
            [u.unit_id for u in pht.reference_units(units, 0.67)], ["A", "C"]
        )
        self.assertEqual(len(pht.reference_units(units, 0.01)), 1)
        for bad_fraction in (0, -0.1, 1.01):
            with self.assertRaises(ValueError):
                pht.reference_units(units, bad_fraction)

    def test_training_graph_uses_the_correct_targets_at_every_stage(self):
        units, calls = training_units(), []
        train_stage = pht._fit_stage

        def record(network, inputs, targets, *args):
            calls.append((network, inputs, targets))
            train_stage(network, inputs, targets, *args)

        with patch("pht._fit_stage", side_effect=record):
            model = pht.fit_pht(
                units,
                reference_fraction=0.34,
                epochs=2,
                hidden_size=4,
                head_size=5,
                dropout=0,
            )
        self.assertEqual(
            [call[0] for call in calls],
            [model.reference_clock, model.sensor_clock, model.rul_network],
        )
        self.assertEqual(len(calls[0][1]), 1)
        torch.testing.assert_close(
            calls[0][1][0], torch.column_stack((units[0].sensors, units[0].rul))
        )
        torch.testing.assert_close(calls[0][2][0], units[0].time.float())
        for i, u in enumerate(units):
            with torch.no_grad():
                anchor = model.reference_clock(torch.column_stack((u.sensors, u.rul)))[
                    -1
                ]
            expected = pht.align_timeline(u.time, anchor)
            torch.testing.assert_close(calls[1][1][i], u.sensors)
            torch.testing.assert_close(calls[1][2][i], expected)
            torch.testing.assert_close(
                calls[2][1][i], torch.column_stack((u.sensors, expected))
            )
            torch.testing.assert_close(calls[2][2][i], u.rul)

    def test_inference_anchors_to_supplied_cutoff_without_training_teacher(self):
        model = pht.PHTModel(2, 4, 5, 0).eval()
        time = torch.tensor([2, 5, 10])
        sensors = torch.tensor([[10.0, 1.0], [20.0, 2.0], [80.0, 3.0]])
        with (
            patch.object(model.reference_clock, "forward", side_effect=AssertionError),
            patch.object(model.sensor_clock, "forward", side_effect=lambda x: x[:, 0]),
            patch.object(
                model.rul_network, "forward", side_effect=lambda x: x[:, -1]
            ) as head,
        ):
            early = model(time[:2], sensors[:2])
            torch.testing.assert_close(
                head.call_args.args[0],
                torch.tensor([[10.0, 1.0, 17.0], [20.0, 2.0, 20.0]]),
            )
            torch.testing.assert_close(early.pht, torch.tensor([17.0, 20.0]))
            self.assertEqual(float(early.rul), 20.0)
            torch.testing.assert_close(
                model.estimate_pht(time, sensors), torch.tensor([72.0, 75.0, 80.0])
            )

    def test_variable_length_batch_matches_loss_on_real_observations(self):
        network = pht._SequenceRegressor(2, 4, 5, 0)
        expected = copy.deepcopy(network)
        units = training_units()
        xs, ys = [u.sensors for u in units], [u.rul for u in units]
        expected.fit_scales(xs, ys)
        optimizer = torch.optim.Adam(expected.parameters(), lr=0.003)
        errors = torch.cat(
            [(expected(x) - y) / expected.target_scale for x, y in zip(xs, ys)]
        )
        errors.square().mean().backward()
        optimizer.step()
        pht._fit_stage(network, xs, ys, epochs=1, batch_size=len(xs), lr=0.003)
        for actual, manual in zip(network.parameters(), expected.parameters()):
            torch.testing.assert_close(actual, manual, atol=1e-5, rtol=1e-5)

    def test_checkpoint_roundtrip_includes_fitted_scales(self):
        units = training_units()
        model = pht.fit_pht(units, hidden_size=4, head_size=5, dropout=0.2, epochs=1)
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        buf.seek(0)
        restored = pht.PHTModel(2, 4, 5, 0.2).eval()
        restored.load_state_dict(torch.load(buf, weights_only=True))
        with torch.inference_mode():
            expected = model(units[1].time[:1], units[1].sensors[:1])
            actual = restored(units[1].time[:1], units[1].sensors[:1])
        self.assertTrue(torch.isfinite(actual.rul))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_history_validation(self):
        model = pht.PHTModel(2)
        for time, sensors in (
            ([1, 1], [[0, 0], [0, 0]]),
            ([1], [[0]]),
            ([1], [[float("nan"), 0]]),
            ([], []),
        ):
            with self.assertRaises(ValueError):
                model(time, sensors)

    def test_fd001_column_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "one_engine.txt"
            path.write_text("1 1 " + " ".join(str(i) for i in range(1, 25)))
            _, x = read_histories(path)[1]
        self.assertEqual(
            x[0].tolist(),
            [1, 2, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 18, 20, 23, 24],
        )


if __name__ == "__main__":
    unittest.main()
