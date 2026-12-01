# CA-RAOCS: Conditional Aggregation for Resource-Aware Wireless Federated Learning

This repository provides the Python implementations of RAOCS and its conditional-aggregation extension, CA-RAOCS, for resource-aware federated learning over wireless networks.

## Overview

**RAOCS** jointly optimizes client sampling and wireless resource allocation under communication, computation, and energy constraints.

**CA-RAOCS** extends RAOCS with conditional aggregation and update preparation. Aggregation takes place only when the number of sampled clients reaches a configurable threshold. When the threshold is not met, clients can prepare updates for subsequent scheduling rounds while the global model remains unchanged.

## Repository structure

```text
CA-RAOCS/
├── RAOCS/                  # Baseline implementation
│   ├── config.py
│   ├── run_simulation.py
│   └── src/
├── CA-RAOCS/               # Conditional-aggregation extension
│   ├── config.py
│   ├── run_simulation.py
│   └── src/
├── plot_E1.py              # Experiment E1
├── plot_E2.py              # Experiment E2
├── plot_E3.py              # Experiment E3
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 or later is recommended.

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

For GPU support, install a compatible version of PyTorch and torchvision for your system.

## Running simulations

Each implementation has its own configuration file and simulation entry point.

To run RAOCS:

```bash
cd RAOCS
python run_simulation.py
```

To run CA-RAOCS, return to the repository root and execute:

```bash
cd CA-RAOCS
python run_simulation.py
```

Simulation parameters can be adjusted in the corresponding `config.py` file.

The default configurations use a short simulation for initial testing. They are not intended to reproduce every experiment in the paper without adjustment.

## Datasets

The implementations support:

- Fashion-MNIST
- CIFAR-10
- CIFAR-100

Datasets are downloaded automatically using torchvision when needed. Downloaded datasets are excluded from Git.

## Experiments and plotting

The workshop paper includes three experiments:

- **E1:** Comparison between RAOCS and CA-RAOCS.
- **E2:** Sensitivity to the aggregation threshold.
- **E3:** Impact of computation-time heterogeneity.

The plotting scripts are:

```bash
python plot_E1.py
python plot_E2.py
python plot_E3.py
```

These scripts read locally generated JSON experiment results from:

- `RAOCS/results/`
- `CA-RAOCS/results/`

They save figures in `CA-RAOCS/figures/`.

The scripts retain the original experiment JSON filename conventions, including the `REAOCS` and `CA_REAOCS` prefixes.

The required result files are not included in the repository. The plotting scripts should be executed only after the corresponding simulations have been completed and the expected JSON files are available.

## Notes

- Experimental datasets are not included.
- Simulation results and generated figures are not included.
- Source code is provided for research and reproducibility.

## Publications

This repository accompanies research on resource-aware client scheduling and conditional aggregation in wireless federated learning.

- **RAOCS:** *Joint Client Scheduling and Resource Allocation for Optimal Federated Learning over Wireless Networks.*
- **CA-RAOCS:** *Conditional Aggregation and Update Preparation for Resource-Aware Wireless Federated Learning.*

## License

This project is distributed under the
[PolyForm Noncommercial License 1.0.0](LICENSE.md).

The source code may be used, studied, modified, and shared
for permitted noncommercial purposes, including academic research,
education, and scientific reproducibility.

Commercial use requires separate authorization from the
copyright holder.
