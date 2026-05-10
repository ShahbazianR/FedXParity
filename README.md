# FedXParity: Unified Fairness, Privacy, and Explainability in Federated Learning

This repository contains the strictly aligned simulation engine and synthetic dataset generation for **FedXParity**, a novel Federated Learning framework that utilizes Maximum Mean Discrepancy (MMD) on Integrated Gradients to enforce both predictive and explanatory fairness.

As demonstrated in our paper, regularizing feature attributions across demographic groups not only reduces explanation disparities (Attribution Gap) but also significantly improves group fairness (EoO Gap) and acts as a gradient-smoothing defense against Membership Inference Attacks (MIAs).

## Key Findings (Validated 2026)

Our framework achieved a superior Pareto frontier in extreme Non-IID scenarios (100 nodes, $\alpha=0.1$):
- **75% Reduction in EoO Gap** (0.0040 vs 0.0164 for FedAvg).
- **Superior Explanatory Fairness** (0.1536 Attribution Gap).
- **High Utility Preservation** (80.5% - 85.0% Accuracy).

## Repository Structure

- `fedxparity_strict.py`: The finalized PyTorch simulation engine. Implements multi-seed execution, unbiased/biased MMD estimators, L2-normalized Integrated Gradients, and the complete metric suite (AUC, EoO, Attribution Gap, MIA).
- `generate_datasets.py`: Strictly aligned synthetic data generation script. Implements the biased probability model from the paper's Equation 8 and Dirichlet partitioning for Non-IID simulation.
- `datasets_strict/`: Directory containing the generated CSV files for IID and Non-IID scenarios.
- `README.md`: This documentation file.

## Prerequisites

The simulation requires Python 3.8+ and the following libraries:

```bash
pip install torch numpy pandas scikit-learn
```

## Reproducibility Workflow

To exactly reproduce the results reported in Table 1 of the manuscript, follow these steps:

### 1. Generate Strictly Aligned Datasets
This script creates three scenarios: IID (10 nodes), Med Non-IID (20 nodes), and High Non-IID (100 nodes).
```bash
python3 generate_datasets.py
```

### 2. Run Federated Simulation
Execute the multi-seed benchmark for a specific scenario. For the 100-node High Non-IID scenario:
```bash
python3 fedxparity_strict.py --scenario non-iid_100nodes --clients 100 --rounds 20 --seeds 3
```

Parameters:
- `--scenario`: `iid_10nodes`, `non-iid_20nodes`, or `non-iid_100nodes`.
- `--clients`: Total number of simulated clients.
- `--rounds`: Number of communication rounds.
- `--seeds`: Number of random seeds for variance ($\pm$) calculation.

## Methodological Highlights

1. **Differentiable Integrated Gradients:** We compute L2-normalized feature attributions while maintaining the computational graph, allowing direct optimization of the model's reasoning process.
2. **Biased MMD Regularizer:** Optimized for smoother gradients during local client updates, ensuring stable convergence in highly heterogeneous settings.
3. **Attribution-Based Privacy Defense:** By aligning gradients across groups, FedXParity reduces the information leakage in explanations, mitigating risks from advanced Membership Inference Attacks.
4. **Baselines Included:** Full implementations of `FedProx (2020)`, `EPFFL (2025)`, and `LGP-FL (2026)` for rigorous comparative analysis.

## Citation

If you use this code or our findings in your research, please cite:
```bibtex
@article{shahbazian2026fedxparity,
  title={FedXParity: A Unified Framework for Fairness, Privacy, and Explainability in Federated Learning},
  author={Shahbazian, Reza and Spathoulas, Georgios and Akbarzadeh, Aida},
  journal={arXiv preprint arXiv:2603.29818},
  year={2026}
}
```
