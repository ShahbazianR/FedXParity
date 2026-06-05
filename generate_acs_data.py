import numpy as np
import pandas as pd
import os

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def generate_strict_data(n_samples, d=10, seed=42):
    np.random.seed(seed)
    X = np.random.randn(n_samples, d)
    S = np.random.randint(0, 2, n_samples)
    
    # Stronger weights for easier learning
    w = np.random.randn(d) * 2.0
    beta1 = 5.0
    beta0 = 5.0
    gamma = 1.0
    
    # P(y=1|x, S) = sigmoid(w^T x + beta1 * S * x0 - beta0 * (1-S) * x1 + gamma * S)
    logits = X @ w + beta1 * S * X[:, 0] - beta0 * (1 - S) * X[:, 1] + gamma * S
    probs = sigmoid(logits)
    y = np.random.binomial(1, probs)
    
    df = pd.DataFrame(X, columns=[str(i) for i in range(d)])
    df['Target'] = y
    df['Sensitive'] = S
    return df

def partition_data(df, num_clients, alpha, seed=42):
    np.random.seed(seed)
    # Dirichlet partitioning on labels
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

def save_scenario(name, num_clients, alpha, total_samples=2000, test_samples=500):
    os.makedirs(f'datasets_strict/{name}', exist_ok=True)
    
    # Generate smaller pool to encourage overfitting
    df_full = generate_strict_data(total_samples + test_samples, seed=42)
    df_test = df_full.iloc[:test_samples].reset_index(drop=True)
    df_train = df_full.iloc[test_samples:].reset_index(drop=True)
    
    df_test.to_csv(f'datasets_strict/{name}/{name}_TEST.csv', index=False)
    
    if alpha is None: # IID
        indices = np.random.permutation(len(df_train))
        splits = np.array_split(indices, num_clients)
        for i, idx in enumerate(splits):
            df_train.iloc[idx].to_csv(f'datasets_strict/{name}/{name}_client_{i}.csv', index=False)
    else: # Non-IID
        client_dfs = partition_data(df_train, num_clients, alpha)
        for i, client_df in enumerate(client_dfs):
            client_df.to_csv(f'datasets_strict/{name}/{name}_client_{i}.csv', index=False)

if __name__ == "__main__":
    print("Generating strictly aligned datasets...")
    # Low Nodes IID (10)
    save_scenario('iid_10nodes', 10, alpha=None)
    # Med Nodes Non-IID (20, alpha=0.5)
    save_scenario('non-iid_20nodes', 20, alpha=0.5)
    # High Nodes Non-IID (100, alpha=0.1)
    save_scenario('non-iid_100nodes', 100, alpha=0.1)
    print("Done.")
