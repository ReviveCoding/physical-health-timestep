# C-MAPSS model and training guide

A single PHT fits one F, one G and one H and predicts one remaining useful life (RUL) per engine history. The reference fraction defaults to 40% and the RUL cap to 120 cycles. The four-subset benchmarks below use a separate ensemble of 30 models trained with seeds 7 through 36.

Engines at the same recorded cycle can differ in initial wear and operating history. PHT places their observations on a common time axis learned from completed engine runs. [Project overview](README.md) · [Research paper](https://doi.org/10.1016/j.ress.2022.108717) · [Release](https://github.com/ReviveCoding/physical-health-timestep/releases/tag/v0.1.0)

## Run the FD001 checkpoint

Save the seed-7 checkpoint ZIP in the repository root. The data preparation script downloads the 11.85 MiB NASA archive and extracts the 5.48 MiB FD001 subset. [FD001 checkpoint](https://github.com/ReviveCoding/physical-health-timestep/releases/download/v0.1.0/pht-FD001-single-seed7.zip)

```bash
python -m pip install -r requirements.txt
python prepare_data.py data --subsets FD001
python -m zipfile -e pht-FD001-single-seed7.zip pretrained/fd001
python predict.py pretrained/fd001/single.pt data/test_FD001.txt output/predictions.json --device cpu
python score.py output/predictions.json data/RUL_FD001.txt output/scores.json
```

On the 100 FD001 test engines, the single model's endpoint RMSE is 10.4163 cycles with labels capped at 120 and 12.5225 against the original labels. The 30-model ensemble scores 9.5913 with the 120-cycle cap.

## RUL cap in the original paper

Figure 9 (p. 8) compares initial RUL values of 115, 120, 125 and 130 cycles at a 40% reference fraction. The plotted minima for FD001 through FD004 are 115, 115, 120 and 115, respectively. For the comparison with published methods, Section 4.3.3 (p. 9) adopts 120 cycles. This implementation uses 120 for that comparison and carries the FD001 epoch count, reference fraction and cap over to the other subsets without tuning on their test errors. [Bae and Xi (2022)](https://doi.org/10.1016/j.ress.2022.108717)

## RMSE at the last observed cycle

| Subset | Member, cap 120 | Shared, cap 120 | Member, raw | Shared, raw | Shared minus member, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| FD001 | 9.5913 | 9.6966 | 11.7057 | 11.8262 | +0.1053 [-0.0692, +0.2994] |
| FD002 | 11.3746 | 11.7132 | 26.1166 | 26.2257 | +0.3385 [+0.0498, +0.6345] |
| FD003 | 9.4007 | 10.0223 | 12.3298 | 12.8771 | +0.6216 [+0.1725, +1.1415] |
| FD004 | 14.4473 | 14.6942 | 28.3971 | 28.5816 | +0.2469 [-0.0144, +0.5014] |

All values are in cycles. For each engine, average the 30 RUL predictions, then score that mean against either `min(official RUL, 120)` or the original label. Predictions are unclipped. The 95% percentile interval for the difference uses 10,000 paired bootstrap samples of test engines with fixed weights. Each subset's `scores_member.json` and `scores_shared.json` in `runs/` also report per-seed RMSE. The maximum official endpoint labels are 145, 194, 145 and 195 cycles for FD001 through FD004.

Table 5 of the paper reports PHT RMSEs of 9.75, 12.90, 12.16 and 23.10 for FD001 through FD004. Section 4.3.7 reports a 50% reference fraction for the FD002 result of 12.90. The PyTorch measurements above use 40% in all four subsets and the 360-epoch schedule selected on FD001. The original MATLAB scripts were unavailable.

## Data and features

| Subset | Training engines / rows | Test engines / rows | Reference engines | Operating conditions / fault modes | Input features | Extracted data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FD001 | 100 / 20,631 | 100 / 13,096 | 40 | 1 / 1 | 17 | 5.48 MiB |
| FD002 | 260 / 53,759 | 259 / 33,991 | 104 | 6 / 1 | 24 | 14.13 MiB |
| FD003 | 100 / 24,720 | 100 / 16,596 | 40 | 1 / 2 | 17 | 6.71 MiB |
| FD004 | 249 / 61,249 | 248 / 41,214 | 99 | 6 / 2 | 24 | 16.51 MiB |

Following Section 4.3.2, FD001 and FD003 use operating settings OS1 and OS2 and sensors 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20 and 21. FD002 and FD004 use all three operating settings and all 21 sensors. Engine ID groups records and cycle gives the observation time. The three text files per subset total 42.83 MiB across all four subsets, including 37.35 MiB for FD002 through FD004. `prepare_data.py` checks the SHA-256 digest of the 11.85 MiB archive. File sizes and digests are in [the dataset manifest](dataset_manifest.json). [NASA PCoE data](https://zenodo.org/records/15346912)

## Training hyperparameters

`FitConfig`, the single-model trainer and the ensemble trainer share the following defaults. The checkpoint and `fit.json` record the settings for each fit. Evaluation checks any explicit overrides against the stored configuration.

| Setting | Default | Command-line option |
|---|---|---|
| Reference fraction | 0.40 | `--reference-fraction` |
| Training and evaluation RUL cap | 120 cycles | `--rul-cap` (`none` for uncapped labels) |
| Epochs per stage | 360 each | `--epochs`, or `--epochs-f`, `--epochs-g`, `--epochs-h` |
| Engines per batch, learning rate | 16, 0.003 | `--batch-size`, `--lr` |
| LSTM layers, hidden dimension | 1, 35 | `--num-layers`, `--hidden-size` |
| Hidden linear layer width, dropout | 50, 0.5 | `--head-size`, `--dropout` |
| Dropout between LSTM layers | 0 | `--lstm-dropout` (two or more layers) |
| Optimizer | Adam | `--optimizer adam` or `adamw` |
| Adam β₁, β₂, ε, weight decay | 0.9, 0.999, 1e-8, 0 | `--beta1`, `--beta2`, `--eps`, `--weight-decay` |
| Training seed | 7 | `--seed` |
| Ensemble size, first seed | 30, 7 | `--members`, `--seed-start` |

The cap applies to the known RUL supplied to F and the target used by H. G's PHT targets and the model predictions retain their full range. Each unidirectional network uses its own training-set normalization and minimizes standardized MSE over observed timesteps.

Single checkpoints trained on the same data with matching settings and different seeds can be combined with `python ensemble.py combined.pt seed7/single.pt seed8/single.pt`. Load the resulting checkpoint with `predict.py`.

## Training and inference

| Stage | Input | Target or output |
| --- | --- | --- |
| F, reference clock | Selected sensors, operating settings and known training RUL | Learn the recorded cycle (LT) on the longest-running 40% of training engines. Apply F to the complete history of every training engine and take its final PHT. |
| Training time alignment | Final PHT and recorded cycles for one engine | At time t, PHT(t) = PHT(last) − [LT(last) − LT(t)]. In an ensemble, `member` uses each seed's own endpoint estimate. `shared` averages the 30 F estimates per engine. |
| G, sensor clock | History of sensors and operating settings | Predict the aligned training PHT at each observation. |
| H, RUL predictor | Sensor and operating history plus the aligned training PHT | Predict min(failure cycle − current cycle, 120) at each observation across all training engines. |
| New engine | Sensors, operating settings and cycles observed through the prediction time | G estimates the final PHT for that prefix. Align its timeline and pass it with the observations to H. H's final output is the current RUL. An optional ensemble averages the members' RUL predictions. |

Training uses known RUL as an input to F and as the target for H. G learns from the PHT derived from labeled training runs. On test engines, `score.py` reads the official endpoint RUL only after predictions have been saved. Use `predict.py --observed-steps` to predict at an earlier point. G estimates a new anchor from that prefix.

Each stage has one unidirectional LSTM with 35 hidden units, a 50-unit linear layer, dropout of 0.5 and one linear output. Adam uses a learning rate of 0.003, β₁ = 0.9, β₂ = 0.999, ε = 1e-8 and zero weight decay. Each epoch shuffles full engine histories in batches of 16. Right padding is excluded from standardized MSE. Each stage fits input minima and ranges and the target mean and population standard deviation on its own training data. Constant inputs use a scale of 1. Training and weights use float32. Ensemble predictions are averaged at higher precision. The reference count is the floor of the fraction times the number of training engines, with a minimum of one. Ties in observed duration are broken by engine ID as a string.

## Running the model

Run these commands from the repository root using Python 3.10 or later and PyTorch 2.8.0. The tested NVIDIA configuration uses the CUDA 12.8 build. Install that build before installing the remaining dependencies. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v280)

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare_data.py data
python run_cmapss.py data my_training --subsets FD001 FD002 FD003 FD004 --device cuda:0
python run_cmapss.py data fd002_50 --subsets FD002 --reference-fraction 0.50 --rul-cap 125
python train_ensemble.py data/train_FD002.txt fd002_ensemble --reference-fraction 0.50 --members 30 --device cuda:0
```

A default fit writes `single.pt` and reuses a completed checkpoint with the same settings. The external ensemble trainer can resume completed seeds and stages. Use `--device cpu --workers 3` to train seeds in parallel on CPU or one worker per GPU. `--device auto` selects an available CUDA device or falls back to CPU. An explicit unavailable CUDA device raises an error. Use a separate output directory when changing training data, device, seeds or the cap. To repeat the Figure 9 sensitivity study, set `--rul-cap` to 115, 120, 125 or 130 in separate directories. The benchmark default is 120. Replay checks an explicit cap against the checkpoint.

Replay the four released ensembles or predict from a partial engine history with these commands.

```bash
python run_cmapss.py data runs --subsets FD001 FD002 FD003 FD004 --evaluate-only --device cpu --results-dir replay
python predict.py runs/FD004/member.pt data/test_FD004.txt pred_engine1.json --engine 1 --observed-steps 20 --device cuda:0
python verify_benchmark.py data runs
python verify_weights.py runs/FD004 runs/FD004 data/test_FD004.txt
python verify_cuda.py --device cuda:0 --data data --output gpu_check.json
python -m unittest discover -p 'test*.py'
```

For `run_cmapss.py --evaluate-only`, explicit `--epochs`, `--members` and `--seed-start` values must agree with the checkpoint. Omit them to use the stored epochs and seeds.

## Verification and outputs

The CPU benchmark replay reproduced 42,420 per-engine, per-seed endpoint RUL outputs across four subsets. Changing observations after a prediction cutoff left that prefix's PHT and RUL unchanged. The CUDA check used PyTorch 2.8.0+cu128 on an RTX 4090 Laptop GPU with five FD004 training engines, two test engines, two seeds and two epochs per stage. It covered F/G/H training, inference with both ensemble modes and CPU checkpoint loading. The maximum CPU/GPU PHT or RUL difference for the sampled outputs was 0.000816 cycles. All 39 regression tests passed on the CUDA host at the v0.1.0 release. [Verification records](verification/) · [Current CI](https://github.com/ReviveCoding/physical-health-timestep/actions/workflows/tests.yml)

Each subset in `runs/` contains the two ensemble checkpoints, fit settings, seed-specific training PHTs, per-engine predictions by seed, capped and raw scores, and verification records. The deployed checkpoints contain G and H weights, normalization statistics and seeds. The repository also includes training code for all three stages and the data preparation script. `SHA256.json` lists file digests.
