# C-MAPSS checkpoint guide

The [ensemble release](https://github.com/ReviveCoding/physical-health-timestep/releases/tag/weights-v0.1.0) provides two archives. Use a fresh directory for each replay. Both commands run on CPU without training and write the endpoint estimates and per-seed scores. Install the repository requirements with Python 3.12.

```bash
python -m pip install -r requirements.txt
python prepare_data.py data
python -m zipfile -e pht-30.zip fixed
python replay_ensembles.py data fixed-output --weights fixed
python -m zipfile -e pht-sweep.zip selected
python replay_ensembles.py data selected-output --weights selected --sweep
```

The fixed archive contains the eight 30-member checkpoints in the repository. Its member and shared modes use a 40% reference fraction. The [benchmark CSV](PHT_CMAPSS_RMSE.csv) gives the target scores. Each prediction uses only observations through the last available cycle.

The sweep archive contains six ensembles of ten models each, seeds 7 through 16. Each model trained for 360 epochs per stage with a 120-cycle cap. The release retains the reference fractions that minimized either the average of individual RMSEs or the RMSE of the mean prediction. These fractions were selected using test outcomes. Treat the minima as descriptive results.

| Subset | Fraction for individual mean | Fraction for ensemble | Archived ensemble RMSE | CPU replay |
|---|---:|---:|---:|---:|
| FD001 | 30% | 30% | 9.33346 | 9.33346 |
| FD002 | 80% | 90% | 10.34845 | 10.34845 |
| FD003 | 100% | 100% | 8.48746 | 8.48747 |
| FD004 | 90% | 60% | 13.71498 | 13.71525 |

The [sweep manifest](sweep.csv) preserves both original metrics for each fraction. The replay prints signed differences and flags an absolute discrepancy greater than 0.001 cycles, a numerical check for this release. The separately reported CPU measurements used PyTorch 2.15.0. The fixed benchmark replay used PyTorch 2.8.0. The CPU and original predictions differ by up to 0.02272 cycles per engine on the four selected ensemble runs.

To infer one engine without labels, run the following command after extraction.

```bash
python predict.py selected/FD004-ref060.pt data/test_FD004.txt engine.json --engine 1 --device cpu
```
