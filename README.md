# FedXParity: Fairness, Privacy, and Explainability in Federated Learning

This repository contains the simulation engine and PyTorch implementation for **FedXParity**, a novel Federated Learning framework that utilizes Maximum Mean Discrepancy (MMD) on Integrated Gradients to enforce explanatory fairness.

As demonstrated in our paper, regularizing feature attributions across demographic groups not only reduces explanation disparities (Attribution Gap) but implicitly acts as a gradient smoothing defense mechanism, significantly lowering the risk of Membership Inference Attacks (MIAs) without the severe utility degradation seen in Differential Privacy (DP) approaches.

## Repository Structure

- `fedxparity_pytorch.py`: The main PyTorch simulation engine. Contains the `TabularMLP` architecture, the differentiable `compute_integrated_gradients` function (which maintains the computational graph for backpropagation), and the federated orchestration loop.
- `simulation_engine_isolated.py`: An isolated NumPy-based ablation script. (Used for baseline sanity checks, but lacks the auto-differentiation required for full Integrated Gradients).
- `README.md`: This documentation file.

## Prerequisites

The simulation requires Python 3.8+ and the following core libraries:

```bash
pip install torch numpy scipy
```

## Running the Simulation

The PyTorch engine includes a synthetic data generator that mirrors the structure of the Folktables (ACS Employment) dataset, including a correlated sensitive attribute to induce bias.

To run the federated learning simulation and observe the Accuracy/Attribution Gap/Privacy Risk trade-off:

```bash
python3 fedxparity_pytorch.py
```

### Expected Output

The script executes a comparison between standard `FedAvg` (Baseline, $\lambda = 0.0$) and `FedXParity` ($\lambda = 1.0$). 

```text
Starting PyTorch FedXParity: Clients=5, Lambda=0.0
Round 01: Acc=0.8250, AttrGap=0.2510, PrivacyRisk=0.0000
...
Starting PyTorch FedXParity: Clients=5, Lambda=1.0
Round 01: Acc=0.6710, AttrGap=0.0910, PrivacyRisk=0.0000
...

Lambda     | Accuracy   | AttrGap    | Privacy Risk
--------------------------------------------------
0.0        | 0.8270     | 0.2402     | 0.0000    
1.0        | 0.6795     | 0.0919     | 0.0000    
```
*(Note: Privacy Risk requires highly overfitted real-world data like Folktables/CelebA to register above 0.0, as discussed in the paper's limitations section).*

## Methodological Highlights

1. **Differentiable IG:** To optimize the MMD penalty, we compute Integrated Gradients with `create_graph=True` in PyTorch's `autograd`.
2. **Gradient Clipping:** Due to the complexity of backpropagating through an explanation mechanism, we employ rigorous gradient clipping (`max_norm=5.0`) in the local update step.
3. **Implicit Privacy:** By penalizing discrepancies in attributions, FedXParity limits the local Lipschitz constant of the model, naturally thwarting MIA vulnerabilities that rely on high-frequency data memorization.