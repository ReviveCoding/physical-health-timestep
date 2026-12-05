# Physical Health Timestep (PHT)

PyTorch implementation of the three-stage LSTM for remaining useful life (RUL) estimation described by Jinwoo Bae and Zhimin Xi. During training, completed engine histories and their RUL labels provide PHT targets. At inference, each model estimates PHT and RUL from the engine's observed sensor history. [Research paper](https://doi.org/10.1016/j.ress.2022.108717)

## Train a single PHT

The default fit trains one F, one G and one H. F learns from the longest 40% of completed training engines. The default RUL cap is 120 cycles. Both settings can be changed per run. G estimates PHT from the sensor history available at the prediction time.

```bash
python -m pip install -r requirements.txt
python prepare_data.py data
python train.py data/train_FD001.txt my_single --device auto
python run_cmapss.py data my_runs --subsets FD002 --reference-fraction 0.50 --rul-cap 125
python run_cmapss.py data my_uncapped --subsets FD002 --rul-cap none
```

The standalone checkpoint is `single.pt`. In Python, use `fit_pht(units, config=FitConfig(reference_fraction=0.5, rul_cap=125), seed=7)`. A seed passed to the Python API runs in an isolated random stream. Omitting it uses the caller’s stream. Training commands default to seed 7. Run `python train.py --help` for the complete configuration.

## Optional deep ensemble

`ensemble.py` combines independently seeded PHTs. The external trainer defaults to 30 seeds and member-specific training PHTs. The optional `shared` mode averages training PHT anchors across seeds before fitting G and H.

```bash
python train_ensemble.py data/train_FD001.txt my_ensemble --members 30 --seed-start 7
python run_cmapss.py data ensemble_runs --subsets FD002 --ensemble --members 30 --reference-fraction 0.50
```

To combine existing single checkpoints trained with the same data and configuration, run the following commands.

```bash
python ensemble.py combined.pt seed7/single.pt seed8/single.pt
python predict.py combined.pt data/test_FD001.txt predictions.json
```

The repository includes historical 30-member ensembles for all four subsets. They used 360 epochs per stage and a 120-cycle RUL cap. The FD001 single model at seed 7 gives endpoint RMSE 10.4163. Averaging the 30 member-specific models gives 9.5913. [Benchmark results](PHT_CMAPSS_RMSE.csv) · [Training settings](MODEL.md#training-hyperparameters)

## Reproduce the results

After preparing the data with Python 3.10 or later, run these commands from the repository root.

```bash
python run_cmapss.py data runs --subsets FD001 FD002 FD003 FD004 --evaluate-only --device cpu --results-dir replay
python verify_benchmark.py data runs
```

The NASA archive is 11.85 MiB. The extracted data for all four subsets occupies 42.83 MiB. To train a new ensemble on an NVIDIA GPU, install the CUDA build of PyTorch, then select the device with `--device cuda:0`. [Installation and training commands](MODEL.md#running-the-model)

[Timestep and RUL cap experiment design](ABLATIONS.md) · [Results on FD001 through FD004](comparison_results/README.md)
