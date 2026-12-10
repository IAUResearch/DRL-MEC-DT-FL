# DRL-MEC-DT-FL

Code for the paper *A Federated Learning Framework Integrating Deep Reinforcement Learning and Digital Twin for Computation Offloading and Resource Allocation in Mobile Edge Computing*.

The framework has three parts that share one simulated mobile edge computing (MEC) network:

1. **Digital twin (DT):** a per-device constant-velocity Kalman filter that forecasts each device's distance, channel gain and outage probability.
2. **Multi-agent RL:** MATD3 (and MADDPG for comparison) with a hybrid discrete-continuous action: local/offload and channel choice, plus continuous CPU frequency, transmit power and offloading fraction. A DT-based action shield and a reference plan make the learning stable.
3. **Federated learning (FL):** FedAvg, FedProx and FedSGD on non-IID data (Dirichlet, α = 0.1), where client selection uses delivery probabilities predicted by the DT and the MEC simulator (deadlines, stragglers, upload budget).

## Repository layout

```
rl/                         offloading and resource allocation with multi-agent RL and the DT
  env.py                    MEC environment: mobility, channel, interference, battery, DT, reward
  agents.py                 MATD3 and MADDPG, hybrid action, Gumbel-Softmax for the discrete part
  baselines.py              Random, LocalMax, Local, OffloadAll, Greedy (reference plan), Oracle
  train.py                  train one controller, noise-free evaluation, checkpoint and results
  experiments.py            all experiment suites (main, ablation, horizon, battery, speed, ...)
  plot.py                   figures and tables (mean ± std, Welch and paired t-tests)
  tests.py                  sanity checks; run these first
  dt_eval/                  Kalman-filter location-prediction evaluation
fl/                         federated learning on the same network
  main.py                   FedAvg / FedProx / FedSGD, optionally with --mec
  mec_fl.py                 MEC network seen by FL, reliability-aware client selection
  plot_fl.py                accuracy, delivered-client and energy curves
  FLAlgorithms/             servers, users and optimizers
  utils/                    models and data loading
  data/                     dataset generators (MNIST, EMNIST, Severstal)
step1_test.py ... step8_fl_table.py
                            numbered pipeline scripts (designed to be run with F5 in Spyder)
```

## Requirements

- Python 3.9 or newer
- PyTorch (tested with 2.8.0, CUDA 12.6), NumPy, SciPy, Matplotlib, h5py, tqdm, pandas, Pillow

```bash
pip install torch torchvision numpy scipy matplotlib h5py tqdm pandas pillow
```

A CUDA GPU is optional but strongly recommended for the FL experiments (ResNet-18 on Severstal). Results in the paper were produced on an NVIDIA GeForce RTX 3060 Laptop GPU.

## Quick start (terminal)

```bash
cd rl
python tests.py                                          # must print ALL TESTS PASSED
python experiments.py --suite main --quick --workers 2   # short pipeline check, not for the paper
python plot.py --results results

# full experiments (hours; resumable, finished runs are skipped)
python experiments.py --suite main --seeds 5 --workers 4
python experiments.py --suite all  --seeds 5 --workers 4
python plot.py --results results
```

## Federated learning

Run from `fl/`, after the RL `main` suite has produced a checkpoint in `rl/results/main/`.

```bash
cd fl/data/Mnist && python generate_niid_dirichlet.py --n_class 10 --sampling_ratio 0.5 --alpha 0.1 --n_user 20 && cd ../..

for sel in random predict reliable oracle; do
  python main.py --dataset Mnist-alpha0.1-ratio0.5 --algorithm FedProx --mec \
      --controller matd3 --mec_ckpt ../rl/results/main/MATD3-DT_seed0.pt --select $sel --times 3
done

python plot_fl.py --runs "results/*.h5" --out fl_mnist.png
```

## Pipeline scripts (Spyder)

The `step*.py` files run the whole pipeline in order. Open each one in Spyder and press F5. Settings are the capitalised lines at the top of each file.

| Script | Purpose |
|---|---|
| `step1_test.py` | Runs the RL sanity tests. Must end with "ALL TESTS PASSED". |
| `step2_rl_quick.py` | Short RL trial run (pipeline check only). |
| `step3_rl_experiments.py` | Full RL experiment suites. Slow; can be split across several consoles. |
| `step4_make_data.py` | Builds the non-IID federated datasets (MNIST, EMNIST, Severstal). |
| `step5_fl_experiments.py` | FL experiments with the MEC network. |
| `step6_kalman_table.py` | Digital-twin Kalman-filter table. |
| `step7_pack_results.py` | Collects results into one folder. |
| `step8_fl_table.py` | Summary table: final accuracy, energy, rounds to target, paired t-tests. |

Dataset files are **not** included. MNIST and EMNIST are downloaded by the generators. Severstal needs the Kaggle "Severstal: Steel Defect Detection" data, and its folder path is set in `step4_make_data.py`. The GeoLife trajectory option in `step6_kalman_table.py` is optional and not used in the paper.

## Reproducibility

- Each experiment is run with several random seeds (5 for RL and MNIST/EMNIST, 3 for Severstal). Evaluation uses fixed seeds that are separate from the training seeds.
- Tables and figures report mean ± standard deviation over seeds.
- `rl/tests.py` checks the environment, the action shield and the training loop before any long run.
- `fl/data/Mnist/make_synthetic_mnist.py` writes a small synthetic dataset with the same layout. Use it only to test the pipeline without internet access. Do not use it for reported results.

## Documentation

- `Guide-v3.pdf` (Persian): what was changed, how to run each experiment, and which figure or table each one produces.
- `Run-in-Spyder.pdf` (Persian): step-by-step instructions for running the pipeline in Spyder.

## Citation

If you use this code, please cite the paper (citation details will be added after publication).

## License

No license has been chosen yet. Until one is added, all rights are reserved by the authors.
