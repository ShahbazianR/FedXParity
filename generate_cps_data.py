import numpy as np
import pandas as pd
import os

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def generate_cps_data(n_samples, d=10, seed=42):
    """
    Generates synthetic CPS data mimicking a Power Grid Substation.
    Features: Voltage, Frequency, Phase Angle, etc.
    Sensitive: Hardware Revision (0: Legacy, 1: NextGen)
    Target: Cyber-Attack (0: Normal, 1: Attack)
    """
    np.random.seed(seed)
    
    # 1. Hardware Distribution (Sensitive Attribute)
    S = np.random.randint(0, 2, n_samples)
    
    # 2. Base Physical Features (Normal Operation)
    # 0: Voltage, 1: Frequency, 2: Phase Angle, 3: Reactive Power, 4: Active Power,
    # 5: Line Current, 6: Transf. Temp, 7: Ambient Temp, 8: Load, 9: Control Signal
    X = np.random.randn(n_samples, d)
    
    # Legacy hardware (S=0) has higher measurement noise and sensor drift
    X[S == 0] += np.random.normal(0, 0.5, (np.sum(S == 0), d))
    
    # 3. Inject Physical Correlations
    # Voltage (0) and Reactive Power (3) are correlated
    X[:, 3] = 0.7 * X[:, 0] + 0.3 * np.random.randn(n_samples)
    # Frequency (1) and Phase Angle (2) are correlated
    X[:, 2] = 0.8 * X[:, 1] + 0.2 * np.random.randn(n_samples)
    
    # 4. Attack Injection (Target)
    # Attacks in CPS often target Voltage (0) or Frequency (1)
    # We define a latent 'danger' score
    w_normal = np.random.randn(d) * 1.5
    
    # The attack detection rationale: 
    # For NextGen (S=1), detection is clean based on Voltage/Freq
    # For Legacy (S=0), detection is obscured by noise and requires observing Temp (6) or Load (8)
    
    # Logic: Target = 1 if danger > threshold
    # Danger depends on hardware type to induce 'Explanatory Disparity'
    danger = X @ w_normal
    
    # Add Hardware-specific detection logic
    # NextGen: Detect via features 0, 1 (Voltage, Freq)
    # Legacy: Detect via features 6, 8 (Temp, Load)
    danger[S == 1] += 4.0 * X[S == 1, 0] - 3.0 * X[S == 1, 1] 
    danger[S == 0] += 3.0 * X[S == 0, 6] + 2.0 * X[S == 0, 8]
    
    probs = sigmoid(danger)
    y = np.random.binomial(1, probs)
    
    df = pd.DataFrame(X, columns=[str(i) for i in range(d)])
    df['Target'] = y
    df['Sensitive'] = S
    return df

def partition_data(df, num_clients, alpha, seed=42):
    np.random.seed(seed)
    label_indices = [np.where(df['Target'] == label)[0] for label in [0, 1]]
    client_indices = [[] for _ in range(num_clients)]
    
    for k in range(2):
        np.random.shuffle(label_indices[k])
        proportions = np.random.dirichlet([alpha] * num_clients)
        proportions = (np.cumsum(proportions) * len(label_indices[k])).astype(int)[:-1]
        splits = np.split(label_indices[k], proportions)
        for i in range(num_clients):
            client_indices[i].extend(splits[i])
            
    return [df.iloc[idx].reset_index(drop=True) for idx in client_indices]

def save_scenario(name, num_clients, alpha, total_samples=5000, test_samples=1000):
    os.makedirs(f'datasets_cps/{name}', exist_ok=True)
    
    df_full = generate_cps_data(total_samples + test_samples, seed=42)
    df_test = df_full.iloc[:test_samples].reset_index(drop=True)
    df_train = df_full.iloc[test_samples:].reset_index(drop=True)
    
    df_test.to_csv(f'datasets_cps/{name}/{name}_TEST.csv', index=False)
    
    if alpha is None: # IID
        indices = np.random.permutation(len(df_train))
        splits = np.array_split(indices, num_clients)
        for i, idx in enumerate(splits):
            df_train.iloc[idx].to_csv(f'datasets_cps/{name}/{name}_client_{i}.csv', index=False)
    else: # Non-IID
        client_dfs = partition_data(df_train, num_clients, alpha)
        for i, client_df in enumerate(client_dfs):
            client_df.to_csv(f'datasets_cps/{name}/{name}_client_{i}.csv', index=False)

if __name__ == "__main__":
    print("Generating CPS-Augmented datasets...")
    # Generate scenarios similar to the paper but for CPS
    save_scenario('cps_iid_10nodes', 10, alpha=None)
    save_scenario('cps_non-iid_20nodes', 20, alpha=0.5)
    save_scenario('cps_non-iid_100nodes', 100, alpha=0.1)
    print("Done. Datasets saved in datasets_cps/")
