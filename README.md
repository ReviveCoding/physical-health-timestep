# Physical Health Timestep (PHT)

PyTorch implementation of the three-stage LSTM for remaining useful life (RUL) estimation described by Jinwoo Bae and Zhimin Xi. During training, completed engine histories and their RUL labels provide PHT targets. At inference, each model estimates PHT and RUL from the engine's observed sensor history. [Research paper](https://doi.org/10.1016/j.ress.2022.108717)

The repository includes the trained ensembles and per-engine forecasts for all four NASA C-MAPSS subsets. Each stage used 360 epochs, with 30 seeds per ensemble and a 120-cycle RUL cap. [Benchmark results](PHT_CMAPSS_RMSE.csv) · [Model and benchmark guide](MODEL.md)

## Reproduce the results

With Python 3.10 or later, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python prepare_data.py data
python run_cmapss.py data runs --subsets FD001 FD002 FD003 FD004 --evaluate-only --device cpu --results-dir replay
python verify_benchmark.py data runs
```

The NASA archive is 11.85 MiB. The extracted data for all four subsets occupies 42.83 MiB. To train a new ensemble on an NVIDIA GPU, install the CUDA build of PyTorch, then select the device with `--device cuda:0`. [Installation and training commands](MODEL.md#running-the-model)

[Timestep and RUL cap experiment design](ABLATIONS.md) · [Results on FD001 through FD004](comparison_results/README.md)
