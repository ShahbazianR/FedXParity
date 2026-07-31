# FedXParity: Unified Fairness, Privacy, and Explainability in Federated Learning

This repository contains the strictly aligned simulation engine and synthetic dataset generation for **FedXParity**, a novel Federated Learning framework that utilizes Maximum Mean Discrepancy (MMD) on Integrated Gradients to enforce both predictive and explanatory fairness.

As demonstrated in our paper, regularizing feature attributions across demographic groups not only reduces explanation disparities (Attribution Gap) but also significantly improves group fairness (EoO Gap) and acts as a gradient-smoothing defense against Membership Inference Attacks (MIAs).

## Key Findings (Validated 2026)

Our framework achieved a superior Pareto frontier in extreme Non-IID scenarios (100 nodes, $\alpha=0.1$):
- **75% Reduction in EoO Gap** (0.0040 vs 0.0164 for FedAvg).
- **Superior Explanatory Fairness** (0.1536 Attribution Gap).
- **High Utility Preservation** (80.5% - 85.0% Accuracy).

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

## Acknowledgement
This project, XAI-Driven Trustworthiness in Federated AI, has received funding from the European Union, via the oc4-2025-TES-02 issued and im-
plemented by the ENFIELD project, under the grant agreement No 101120657.

## Citation
If you use this work, please cite:
```bibtex
@inproceedings{shahbazian2026fedxparity,
  title={FedXParity: A Unified Framework for Fairness, Privacy, and Explainability in Federated Learning},
  author={Shahbazian, Reza and Spathoulas, Georgios and Akbarzadeh, Aida},
  journal={...},
  year={2026}
}
```
