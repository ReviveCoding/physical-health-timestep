# Physical Health Timestep (PHT)

Two engines at the same recorded cycle can be at different stages of degradation. Physical Health Timestep learns a common time axis from completed engine histories and uses it to estimate remaining useful life (RUL) from the observations available on a new engine. This PyTorch implementation of Bae and Xi’s three-stage LSTM runs on CPU or CUDA.

[Paper](https://doi.org/10.1016/j.ress.2022.108717) · [Model and benchmark guide](MODEL.md) · [Pretrained model](https://github.com/ReviveCoding/physical-health-timestep/releases/tag/v0.1.0) · [Test runs](https://github.com/ReviveCoding/physical-health-timestep/actions/workflows/tests.yml)

[Ensemble weights and replay](WEIGHTS.md) · [Releases](https://github.com/ReviveCoding/physical-health-timestep/releases/tag/weights-v0.1.0)

## Best observed C-MAPSS results

Endpoint RUL RMSE in cycles on the official test engines (lower is better). For each subset, the table shows the lowest observed RMSE across ten reference fractions (10% to 100% in 10-point steps). Fractions were selected on the test results and can differ between the single model and the ensemble.

| Subset | Single model (mean RMSE) | Reference fraction | 10-model ensemble RMSE | Reference fraction |
| --- | ---: | ---: | ---: | ---: |
| FD001 | 10.3854 | 30% | 9.3335 | 30% |
| FD002 | 12.7923 | 80% | 10.3485 | 90% |
| FD003 | 9.3802 | 100% | 8.4875 | 100% |
| FD004 | 15.4693 | 90% | 13.7150 | 60% |

Each fraction used the same ten seeds (7–16), with 360 epochs per stage and a RUL cap of 120 cycles. The single-model column averages the ten seed-level RMSEs. The ensemble column averages the ten predictions for each engine before computing RMSE.

## Which script should I run?

| Goal | Entry points | Inputs |
|---|---|---|
| Recalculate 156 comparison scores | [verify_results.py](comparison_results/verify_results.py) | Committed per-engine predictions and NumPy |
| Score the FD001 single model | [prepare_data.py](prepare_data.py), [predict.py](predict.py), [score.py](score.py) | FD001 test data, labels and the seed 7 release checkpoint |
| Replay the four-subset benchmark | [run_cmapss.py](run_cmapss.py) with `--evaluate-only`, then [verify_benchmark.py](verify_benchmark.py) | All four subsets and the bundled ensembles |
| Fit new models | [run_cmapss.py](run_cmapss.py) or [train_ensemble.py](train_ensemble.py) | Training data and a separate output directory |

## Reproduce a prediction

The FD001 release contains a single PHT trained with seed 7. To reproduce its score, save the checkpoint ZIP in the repository root and run the following commands with Python 3.12. The data helper downloads the 11.85 MiB NASA C-MAPSS archive and extracts the 5.48 MiB FD001 subset. [Download the FD001 checkpoint](https://github.com/ReviveCoding/physical-health-timestep/releases/download/v0.1.0/pht-FD001-single-seed7.zip)

```bash
python -m pip install -r requirements.txt
python prepare_data.py data --subsets FD001
python -m zipfile -e pht-FD001-single-seed7.zip pretrained/fd001
python predict.py pretrained/fd001/single.pt data/test_FD001.txt output/predictions.json --device cpu
python score.py output/predictions.json data/RUL_FD001.txt output/scores.json
```

Across the 100 test engines, the endpoint RMSE is 10.4163 cycles with the evaluation RUL capped at 120 and 12.5225 cycles against the original labels. Both scores use the same predictions.

## How PHT works

![Training and inference for one PHT model, with observed predictions for FD001 engines 003 and 036.](docs/figures/pht-algorithm.svg)

[Download the figure as a PDF](docs/figures/pht-algorithm.pdf) · [Download the vector drawing](docs/figures/pht-algorithm.svg)

| Stage | What the network learns | How its output is used |
| --- | --- | --- |
| F · Reference clock | Predict the recorded cycle from sensor measurements, operating settings and known RUL on the longest-lived training engines. | Apply F to the full history of every training engine. Its final PHT anchors that engine’s timeline. |
| G · Sensor clock | Predict the aligned training PHT from sensors and operating settings. | For a new engine, estimate its PHT at the last observation available at prediction time. |
| H · RUL predictor | Predict RUL from sensors, operating settings and the aligned PHT. | Use the timeline anchored by G to predict the new engine’s remaining cycles. |

Alignment preserves elapsed time. If G places cycle 80 at PHT 95, cycle 70 on that same observed history receives PHT 85. Official test RUL labels enter only at scoring. [Model implementation](pht.py)

## Train a model

The default trains one F, one G and one H for 360 epochs each. F uses the longest 40% of completed training engines as its reference set. The RUL cap defaults to 120 cycles. The command below writes the single checkpoint, predictions and scores under `my_runs/FD001/`.

```bash
python run_cmapss.py data my_runs --subsets FD001 --device auto
```

Use `--reference-fraction 0.50` for a 50% reference set, `--rul-cap 125` for a different cap, or `--rul-cap none` for the original RUL labels. The Python API takes the same settings through `FitConfig`. [Configuration and defaults](pht_config.py)

Deep ensembling is optional. To train 30 independently seeded PHTs, run the external trainer. To combine existing single-model checkpoints trained with the same data and settings, run the second command with their paths.

```bash
python train_ensemble.py data/train_FD001.txt ensemble_fd001 --members 30 --seed-start 7
python ensemble.py combined.pt seed7/single.pt seed8/single.pt
```

## Timestep comparison and best observed PHT results

All models use sensors and operating settings. The no-time-input and recorded-cycle baselines each average predictions from 30 models. The last two columns show the best 10-model PHT ensemble from the reference-fraction sweep, selected separately on each subset’s test results. All scores are endpoint RMSE in cycles with a RUL cap of 120.

| Subset | Test engines | No time input (30 models) | Recorded cycle (30 models) | Best PHT (10 models) | Selected fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| FD001 | 100 | 9.9186 | 9.8550 | 9.3335 | 30% |
| FD002 | 259 | 10.8057 | 10.5201 | 10.3485 | 90% |
| FD003 | 100 | 8.6359 | 8.5482 | 8.4875 | 100% |
| FD004 | 248 | 13.8209 | 13.4090 | 13.7150 | 60% |

[30-model comparison results](comparison_results/PHT_Timestep_RUL_Endpoint_RMSE.csv) · [Bundled checkpoint scores](PHT_CMAPSS_RMSE.csv)

Recalculate all 156 endpoint RMSEs from the per-engine predictions in this repository. This check covers 13 training conditions, four subsets and three evaluation label policies.

```bash
python -m pip install "numpy>=1.24"
python comparison_results/verify_results.py
```

To replay the bundled 30-model checkpoints, run the following commands. The extracted data for all four subsets occupies 42.83 MiB. [Experiment design](ABLATIONS.md) · [Detailed comparison](comparison_results/README.md)

```bash
python prepare_data.py data
python run_cmapss.py data runs --subsets FD001 FD002 FD003 FD004 --evaluate-only --device cpu --results-dir replay
python verify_benchmark.py data runs
```

## Citation

Jinwoo Bae and Zhimin Xi (2022). “Learning of physical health timestep using the LSTM network for remaining useful life estimation.” Reliability Engineering & System Safety, 226, 108717. [DOI](https://doi.org/10.1016/j.ress.2022.108717) · [Citation metadata](CITATION.cff)

## Technical report

[PDF](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
