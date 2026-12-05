# Timestep inputs and RUL caps on C-MAPSS

This study varies the final RUL predictor's time input and the stage at which a cap is applied. FD001, FD002, FD003 and FD004 are fitted separately. Completed histories and known RUL are available during training. Each test prediction uses only operating settings, sensors and cycles observed up to that point.

Use `train.py` for a single model and `run_ablation.py` for the 13-condition study. The table gives the released settings. A new run can change `--reference-fraction`, `--rul-cap`, `--comparison-cap`, `--members`, `--seed-start` and the fit options. Prediction, scoring and export use the same `protocol.json`. For example, `--reference-fraction 0.5 --rul-cap 115 --comparison-cap 130 --members 1` compares uncapped labels with two integer caps (115 and 130 cycles) using one seed and a 50% reference set.

## Training conditions

| Final inputs | RUL supplied to F | Training target for H | Conditions |
|---|---|---|---:|
| Operating settings and sensors | N/A | Uncapped, 120, 125 | 3 |
| Operating settings, sensors and recorded cycle (LT) | N/A | Uncapped, 120, 125 | 3 |
| Operating settings, sensors and PHT | Uncapped | Uncapped, 120, 125 | 3 |
| Operating settings, sensors and PHT | 120 or 125 | Same cap as F | 2 |
| Operating settings, sensors and PHT | 120 or 125 | Uncapped | 2 |

The last row adds two controls that cap only the RUL used to learn PHT. There are 11 core conditions and 13 in total. Caps are measured in cycles. Both the PHT timeline and predicted RUL remain unclipped.

F learns recorded cycles from sensors, operating settings and known RUL on the longest-running 40% of training engines. It then estimates the endpoint PHT of every training engine. G learns the timelines aligned to those endpoints from observations alone. H predicts RUL from the observations and the time input specified for that condition. The PHT conditions use a separate F, G and H per seed (`member` mode). Conditions with the same F cap and seed reuse F and G.

F, G and H each use a single unidirectional LSTM with 35 hidden units, a 50-unit linear layer, dropout of 0.5 and one linear output. Each stage trains for 360 epochs using Adam at a learning rate of 0.003, batches of 16 engines and seeds 7 through 36. Training shuffles engines and masks padding in the loss. Each stage fits input minima and ranges and the target mean and standard deviation on its training data. H has the same parameter count with LT or PHT. Omitting the time channel removes 140 input weights. Conditions share initial values for common weights, minibatch ordering and dropout random streams.

## Train and reproduce the study

Run the following from the repository root. The NASA archive is 11.85 MiB and the extracted data for all four subsets occupies 42.83 MiB.

```bash
python -m pip install -r requirements-ablation.txt
python prepare_data.py data
python run_ablation.py data work-cap-study --subsets FD001 --workers 4 --device cpu
python predict_ablation.py data work-cap-study --subsets FD001 --scope all_cycles --workers 2
python score_ablation.py data work-cap-study results-cap-study/FD001 --subsets FD001 --scope all_cycles
```

Rerunning the fit in the same output directory resumes the remaining seeds. By default the released FD001–FD004 CPU checkpoints serve as controls. Pass `--refit-published` on the first run to train every condition on the same new host. Use a separate directory when changing devices or control policy. For CUDA, install a CUDA build of PyTorch and use `--device cuda:0 --workers 1`.

Forecast files record fingerprints of each seed's H weights and normalization state, plus G for PHT conditions, the test-file hash, the inference device and PyTorch version. A matching run reuses the file after checking the engine and seed order and forecast arrays. Changed weights or devices and older forecast formats trigger fresh inference for the affected condition. Existing training checkpoints remain usable.

When the weights and inference device match the released CPU controls, the verifier compares the endpoint prediction for each seed. GPU inference records the maximum difference from the CPU reference. Export also checks predictions on independently truncated histories using the same inference device.

Scoring updates only the requested subsets and scopes. Rescoring endpoints with the same weights preserves existing all-cycle scores. After changing a subset's weights or device, rescore all cycles for that subset before combining results. With several subsets in one result directory, `export_ablation.py` writes their prediction records to separate subdirectories.

## Evaluation

Average the 30 predictions for each engine before scoring the same predictions against raw RUL, `min(RUL, 120)` and `min(RUL, 125)`. Official test labels enter only after predictions have been saved. The primary metric is RMSE at each engine's last observed cycle. All-cycle results report both the square root of the mean of engine-level MSEs and the RMSE pooled over observations. Earlier-cycle truth equals the official endpoint RUL plus the difference between the last observed and current cycles.

G is unidirectional, so its output at cycle k uses only observations through k. The evaluator aligns a separate PHT timeline at each cutoff and supplies that prefix to H. A regression test compares this calculation with predictions made by truncating each history independently.

For each paired comparison, resample test engines within a subset 10,000 times. The 2.5th and 97.5th percentiles of the RMSE differences give a 95% interval for variation across test engines conditional on the fitted ensemble. RMSE is measured in cycles.

[Original paper](https://doi.org/10.1016/j.ress.2022.108717)
