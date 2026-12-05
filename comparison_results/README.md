# C-MAPSS results by time input and RUL cap

The four subsets contribute 44 core conditions and eight additional controls, for 52 subset–condition combinations. Each condition uses 30 models (seeds 7 through 36) and 360 epochs per stage. Models train and predict on CPU in float32. Ensemble averaging and RMSE use float64. Every model takes sensors and operating settings as inputs. RMSE is in cycles, with lower values indicating smaller errors.

## Main findings

1. With training and evaluation labels capped at 120, PHT has the lowest endpoint RMSE on FD001 (9.59). Recorded cycle (LT) has the lowest RMSE on FD002 (10.52), FD003 (8.55) and FD004 (13.41).
2. Across all 13 conditions scored against uncapped official labels, the lowest RMSE is 11.71 for PHT on FD001 (F and H capped at 120). LT with H capped at 125 gives the lowest raw-label RMSE on FD002 (24.06), FD003 (10.81) and FD004 (26.33).
3. With evaluation fixed at 120, capping the H training target at 120 changes PHT RMSE by −8.87, −10.70, −21.83 and −24.16 cycles on FD001 through FD004. Also capping the RUL supplied to F changes RMSE by another −0.01, +0.33, −0.32 and −0.11 cycles, respectively.

## Model and training

LT is the engine's recorded operating cycle. PHT places the engine's history on a common time axis learned from training runs. F fits the longest-running 40% of engines with complete histories and known RUL and estimates the endpoint PHT for every training engine. G estimates PHT from an observed history. H uses the inputs in the corresponding condition to predict RUL. Each test prediction uses sensors, operating settings and recorded cycles through its own cutoff.

Every H uses a single unidirectional LSTM with 35 hidden units, a 50-unit linear layer, dropout of 0.5 and one scalar output. LT and PHT use the same number of parameters. Omitting the time input removes 140 input weights. Adam uses a learning rate of 0.003 and batches of 16 engines. Five-fold validation on FD001 training engines selected 360 epochs for all four subsets. Conditions share seeds, common initial weights, minibatch order and dropout random streams. Predictions are averaged across the 30 models per engine and cycle. For FD001–FD003, replay reproduced the per-engine, per-seed predictions of the earlier 120/120 controls. The FD004 control was refitted on the comparison host. Its cap-120 RMSE was 14.324, versus 14.447 for the earlier ensemble. [Reference comparison](published_reference_comparison.csv)

An independent CPU repeat using the same 30 seeds gave FD002 cap-120 RMSEs of 10.898 for sensors and settings, 10.618 with LT, and 11.318 with PHT. The main table reports the original run. Across 13 training conditions and three evaluation targets, the largest absolute difference between the two runs' 39 endpoint RMSEs was 1.267 cycles. [Independent FD002 repeat](FD002_independent_replication.csv)

## Endpoint RMSE

Each cell gives RMSE against a cap of 120, a cap of 125 and raw RUL, in that order. Within a cell all three scores use the same predictions. Compare models within one evaluation target to assess a training-cap change. Official endpoint RUL exceeds 120 for 13/100 FD001, 67/259 FD002, 17/100 FD003 and 71/248 FD004 engines.

For a cap applied only at evaluation, read the desired evaluation value from a row with uncapped training RUL. For a cap on the final training target, use an uncapped F and a capped H. For a cap throughout PHT and RUL training, use the row with the same cap on F and H. The PHT timeline and predicted RUL retain their full range in every condition.

| Final inputs | RUL supplied to F | RUL target for H | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- | --- | --- |
| Sensors and settings | N/A | Uncapped | 21.53 / 21.14 / 20.39 | 22.06 / 21.16 / 24.11 | 30.74 / 29.75 / 28.10 | 42.39 / 41.11 / 36.63 |
| Sensors and settings | N/A | 120 | 9.92 / 10.45 / 11.99 | 10.81 / 11.84 / 25.56 | 8.64 / 9.26 / 11.46 | 13.82 / 14.70 / 27.90 |
| Sensors and settings | N/A | 125 | 10.34 / 10.70 / 11.95 | 10.94 / 11.63 / 24.46 | 9.07 / 9.36 / 10.99 | 14.00 / 14.57 / 26.75 |
| Sensors and settings + LT | N/A | Uncapped | 21.37 / 20.94 / 20.15 | 24.17 / 23.26 / 25.42 | 32.45 / 31.50 / 29.93 | 41.28 / 40.16 / 36.56 |
| Sensors and settings + LT | N/A | 120 | 9.86 / 10.44 / 12.02 | 10.52 / 11.53 / 25.23 | 8.55 / 9.19 / 11.43 | 13.41 / 14.26 / 27.49 |
| Sensors and settings + LT | N/A | 125 | 10.25 / 10.63 / 11.88 | 10.98 / 11.55 / 24.06 | 8.81 / 9.12 / 10.81 | 14.00 / 14.45 / 26.33 |
| Sensors and settings + PHT | Uncapped | Uncapped | 18.47 / 18.19 / 17.66 | 21.75 / 21.05 / 25.34 | 31.56 / 30.66 / 29.35 | 38.60 / 37.64 / 35.68 |
| Sensors and settings + PHT | Uncapped | 120 | 9.60 / 10.19 / 11.76 | 11.04 / 12.09 / 25.86 | 9.72 / 10.27 / 12.36 | 14.44 / 15.36 / 28.54 |
| Sensors and settings + PHT | Uncapped | 125 | 10.12 / 10.54 / 11.80 | 11.28 / 11.92 / 24.65 | 10.33 / 10.58 / 12.14 | 14.71 / 15.27 / 27.26 |
| Sensors and settings + PHT | 120 | 120 | 9.59 / 10.15 / 11.71 | 11.37 / 12.41 / 26.12 | 9.40 / 10.07 / 12.33 | 14.32 / 15.26 / 28.50 |
| Sensors and settings + PHT | 125 | 125 | 10.20 / 10.60 / 11.82 | 11.29 / 12.07 / 25.12 | 9.74 / 10.09 / 11.81 | 14.46 / 15.02 / 27.07 |
| Sensors and settings + PHT | 120 | Uncapped | 17.69 / 17.40 / 16.89 | 20.70 / 20.22 / 26.01 | 35.81 / 34.97 / 33.62 | 39.80 / 38.71 / 35.70 |
| Sensors and settings + PHT | 125 | Uncapped | 17.00 / 16.73 / 16.27 | 19.92 / 19.57 / 26.21 | 35.86 / 35.02 / 33.67 | 38.91 / 37.79 / 34.70 |

## Paired RMSE differences and 95% intervals

Each entry subtracts the second method's RMSE from the first. Negative values favor the first method. The first two comparisons cap training and evaluation RUL at 120. The last two hold H and evaluation fixed and vary only the RUL supplied to F. Each interval is a 95% percentile interval from 10,000 paired resamples of test engines within a subset, conditional on the fitted ensembles.

| Subset | PHT − sensors (120) | PHT − LT (120) | Uncapped F − F 120 (H/eval 120) | Uncapped F − F 125 (H/eval 125) |
| --- | --- | --- | --- | --- |
| FD001 | -0.33 [-1.14, +0.46] | -0.26 [-1.12, +0.52] | +0.01 [-0.53, +0.53] | -0.06 [-0.62, +0.51] |
| FD002 | +0.57 [-0.09, +1.21] | +0.85 [+0.14, +1.58] | -0.33 [-0.59, -0.08] | -0.14 [-0.43, +0.15] |
| FD003 | +0.76 [-0.17, +1.64] | +0.85 [+0.09, +1.52] | +0.32 [-0.15, +0.80] | +0.49 [+0.03, +0.93] |
| FD004 | +0.50 [-0.17, +1.22] | +0.92 [+0.21, +1.70] | +0.11 [-0.24, +0.46] | +0.25 [-0.06, +0.58] |

## Performance across observed cycles

Within each cell, the order is sensors and settings alone, with LT, and with PHT. Both training and evaluation use a cap of 120. For each cutoff k, PHT uses only the history available through the kth observation.

| Subset | Last observation | All cycles, equal weight per engine | All cycles, equal weight per observation |
| --- | --- | --- | --- |
| FD001 | 9.92 / 9.86 / 9.59 | 7.41 / 7.83 / 7.31 | 7.57 / 8.00 / 7.40 |
| FD002 | 10.81 / 10.52 / 11.37 | 9.68 / 9.57 / 10.74 | 10.28 / 10.12 / 11.67 |
| FD003 | 8.64 / 8.55 / 9.40 | 7.94 / 7.52 / 8.11 | 7.35 / 6.84 / 7.54 |
| FD004 | 13.82 / 13.41 / 14.32 | 11.05 / 11.11 / 11.89 | 11.42 / 11.51 / 12.19 |

## Error by true remaining life

Both models use raw training RUL as the input to F. Arrows show the effect of capping the H training target at 120. Both values are scored against the original official labels. The subgroup file also includes signed errors and the 121–125 range for all conditions. [Endpoint subgroups](endpoint_subgroups.csv)

| Subset | Engines with RUL ≤ 120 | RMSE, uncapped H → H 120 | Engines with RUL > 125 | RMSE, uncapped H → H 120 |
| --- | --- | --- | --- | --- |
| FD001 | 87 | 17.64 → 9.51 | 11 | 17.23 → 22.27 |
| FD002 | 192 | 19.86 → 11.24 | 57 | 38.09 → 50.69 |
| FD003 | 83 | 26.29 → 10.30 | 15 | 42.72 → 20.42 |
| FD004 | 177 | 32.15 → 15.51 | 67 | 42.87 → 48.57 |

## Verification

The study includes 275,730 individual seed predictions at test endpoints and 40,909,830 across all observed cycles. In 1,248 comparisons with independently truncated real histories, the largest difference from the all-cycle arrays was 0.000061 cycles. Recalculation covered all 468 RMSEs across the 52 training conditions, three evaluation label policies and three aggregation scopes.

With NumPy installed, run `python verify_results.py PHT_Timestep_RUL_Results.zip` from the extracted results archive. The verifier checks that all four subsets, 13 conditions and three scopes are present. It recalculates 468 detailed RMSEs and checks the 156 endpoint summary values. Add `--official-data data` to verify label-file hashes and per-engine truth.

The results archive's `experiment_code/` contains training, inference and scoring code and the four 120/120 controls. In that directory, run `python -m pip install -r requirements-ablation.txt` and `python prepare_data.py data`. The NASA data occupies 11.85 MiB compressed and 42.83 MiB extracted. [Study commands](../ABLATIONS.md)

