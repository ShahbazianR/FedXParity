# FedXParity: Unified Fairness, Privacy, and Explainability in Federated Learning

This repository provides the official implementation of **FedXParity**, a Federated Learning (FL) framework designed to jointly optimize for accuracy, group fairness, explanatory fairness, and data privacy. 

FedXParity utilizes a novel local regularizer based on **Maximum Mean Discrepancy (MMD)** applied to **Integrated Gradients** attribution distributions. This ensures that the model's reasoning process is equitable across sensitive groups (e.g., race or hardware revisions) while providing a natural gradient-smoothing defense against Membership Inference Attacks (MIAs).

## Repository Structure

- `fedxparity_engine.py`: The core simulation engine. Implements FedXParity and baselines (FedAvg, FedProx, DP-FedAvg, EPFFL, LGP-FL) with a full suite of metrics (Accuracy, AUC, EoO Gap, Attribution Gap, and MIA Advantage).
- `generate_acs_data.py`: Generates the **ACS Employment (Folktables)** synthetic benchmark with strictly aligned biases for reproducibility.
- `generate_cps_data.py`: Generates the **CPS Substation** dataset, simulating a power grid environment with hardware-induced explanatory disparity.
- `requirements.txt`: Python dependencies.

## Prerequisites

The code requires Python 3.8+ and the following libraries:

```bash
pip install -r requirements.txt
```

## Reproducibility Guide

To reproduce the results presented in the paper (100-node Non-IID scenarios), follow these steps:

### 1. Data Generation

Generate the socio-economic and cyber-physical datasets:
```bash
python3 generate_acs_data.py
python3 generate_cps_data.py
```
This will create `datasets_strict/` and `datasets_cps/` directories with IID and Non-IID splits.

### 2. Run Benchmarks

#### ACS Employment Scenario (Table 1)
To run the 100-node High Non-IID experiment for ACS:
```bash
python3 fedxparity_engine.py --scenario non-iid_100nodes --clients 100 --rounds 20 --seeds 3
```

#### CPS Substation Scenario (Table 2)
To run the 100-node High Non-IID experiment for CPS:
```bash
python3 fedxparity_engine.py --scenario cps_non-iid_100nodes --clients 100 --rounds 20 --seeds 3
```

## Key Metrics Explained

1.  **EoO Gap ($\Delta_{EoO}$)**: The absolute difference in True Positive Rates (TPR) between groups.
2.  **Attribution Gap ($\Delta_{Attr}$)**: The $L_1$ distance between the mean feature importance vectors of each group.
3.  **Privacy Risk**: The advantage of a threshold-based Membership Inference Attacker over a random guess (0.5).

## Citation

If you use this work, please cite:
```bibtex
@inproceedings{shahbazian2026fedxparity,
  title={FedXParity: A Unified Framework for Fairness, Privacy, and Explainability in Federated Learning},
  author={Shahbazian, Reza and Spathoulas, Georgios and Akbarzadeh, Aida},
  booktitle={MIST Workshop},
  year={2026}
}
```
