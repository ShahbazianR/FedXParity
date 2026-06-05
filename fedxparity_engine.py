import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os
import argparse
from sklearn.metrics import roc_auc_score

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# ==========================================
# 1. Model Architecture (Strictly 10 inputs)
# ==========================================
class TabularMLP(nn.Module):
    def __init__(self, input_dim=10):
        super(TabularMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x)

# ==========================================
# 2. Explanatory Fairness Components
# ==========================================
def compute_integrated_gradients(inputs, model, steps=10):
    baseline = torch.zeros_like(inputs)
    alphas = torch.linspace(0, 1, steps=steps, device=inputs.device).view(-1, 1, 1)
    
    path = baseline.unsqueeze(0) + alphas * (inputs.unsqueeze(0) - baseline.unsqueeze(0))
    path.requires_grad_(True)
    
    steps_x_batch, features = path.shape[0] * path.shape[1], path.shape[2]
    preds = model(path.reshape(steps_x_batch, features)).reshape(path.shape[0], path.shape[1], 1)
    
    grads = torch.autograd.grad(
        outputs=preds,
        inputs=path,
        grad_outputs=torch.ones_like(preds),
        create_graph=True,
        retain_graph=True
    )[0]
    
    avg_grads = grads.mean(dim=0)
    ig = (inputs - baseline) * avg_grads
    
    # Paper Section 3.3: L2-normalization per-sample
    norms = torch.norm(ig, p=2, dim=1, keepdim=True) + 1e-8
    ig_normalized = ig / norms
    
    return ig_normalized

def rbf_kernel(X, Y, sigma=1.0):
    X_sqnorms = torch.sum(X**2, dim=1, keepdim=True)
    Y_sqnorms = torch.sum(Y**2, dim=1, keepdim=True)
    dist_sq = X_sqnorms - 2 * torch.mm(X, Y.t()) + Y_sqnorms.t()
    return torch.exp(-dist_sq / (2 * sigma**2))

def biased_mmd_squared(X, Y, sigma=1.0):
    m, n = len(X), len(Y)
    if m < 2 or n < 2:
        return torch.tensor(0.0, device=X.device, requires_grad=True)
    K_XX = rbf_kernel(X, X, sigma)
    K_YY = rbf_kernel(Y, Y, sigma)
    K_XY = rbf_kernel(X, Y, sigma)
    return K_XX.mean() + K_YY.mean() - 2 * K_XY.mean()

# ==========================================
# 3. Federated Learning Engine
# ==========================================
class FedXParityClient:
    def __init__(self, X, y, s, client_id):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        self.s = torch.tensor(s, dtype=torch.long)
        self.client_id = client_id
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.X, self.y, self.s = self.X.to(self.device), self.y.to(self.device), self.s.to(self.device)

    def local_train(self, global_model_state, method, lambda_param, lr, epochs, batch_size=64):
        model = TabularMLP().to(self.device)
        model.load_state_dict(global_model_state)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss(reduction='none')
        
        if method == 'epffl':
            model.eval()
            with torch.no_grad():
                initial_loss = criterion(model(self.X), self.y).mean().item()
            epochs = epochs + 2 if initial_loss > 0.6 else epochs
            
        model.train()
        n_samples = len(self.X)
        for epoch in range(epochs):
            permutation = torch.randperm(n_samples)
            for i in range(0, n_samples, batch_size):
                indices = permutation[i:i+batch_size]
                X_b, y_b, s_b = self.X[indices], self.y[indices], self.s[indices]
                optimizer.zero_grad()
                logits = model(X_b)
                individual_losses = criterion(logits, y_b)
                total_loss = individual_losses.mean()
                
                if method == 'fedprox':
                    global_weights = list(global_model_state.values())
                    prox_term = 0.0
                    for p, g_p in zip(model.parameters(), global_weights):
                        prox_term += ((p - g_p.to(self.device))**2).sum()
                    total_loss += (0.1 / 2) * prox_term
                elif method == 'lgp-fl':
                    m0, m1 = (s_b == 0), (s_b == 1)
                    if m0.sum() > 0 and m1.sum() > 0:
                        total_loss += lambda_param * ((individual_losses[m0].mean() - individual_losses[m1].mean())**2)
                elif method == 'fedxparity':
                    m0, m1 = (s_b == 0), (s_b == 1)
                    if m0.sum() > 1 and m1.sum() > 1:
                        ig = compute_integrated_gradients(X_b, model, steps=10)
                        total_loss += lambda_param * biased_mmd_squared(ig[m0], ig[m1], sigma=0.5)
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
        return model.state_dict()

# ==========================================
# 4. Evaluation Suite
# ==========================================
def evaluate_model(model, X_train, y_train, X_test, y_test, s_test):
    model.eval()
    # 1. Non-gradient metrics
    with torch.no_grad():
        logits_test = model(X_test)
        probs_test = torch.sigmoid(logits_test)
        preds_test = (probs_test > 0.5).float()
        acc = (preds_test == y_test).float().mean().item()
        try:
            auc = roc_auc_score(y_test.cpu().numpy(), probs_test.cpu().numpy())
        except:
            auc = 0.5
        def get_tpr(mask):
            if mask.sum() == 0: return 0.0
            tp = ((preds_test[mask] == 1) & (y_test[mask] == 1)).float().sum()
            pos = (y_test[mask] == 1).float().sum()
            return (tp / (pos + 1e-8)).item()
        eoo_gap = abs(get_tpr(s_test == 0) - get_tpr(s_test == 1))

    # 2. Gradient-based metrics
    model.train() # Enable grads
    idx_train = torch.randperm(len(X_train))[:min(500, len(X_train))]
    ig_mem = compute_integrated_gradients(X_train[idx_train], model, steps=5)
    ig_non = compute_integrated_gradients(X_test, model, steps=5)
    
    m_vals = torch.norm(ig_mem, p=2, dim=1).detach().cpu().numpy()
    nm_vals = torch.norm(ig_non, p=2, dim=1).detach().cpu().numpy()
    
    labels = np.concatenate([np.ones(len(m_vals)), np.zeros(len(nm_vals))])
    all_vals = np.concatenate([m_vals, nm_vals])
    best_priv_acc = 0.5
    for t in np.percentile(all_vals, np.linspace(5, 95, 20)):
        best_priv_acc = max(best_priv_acc, np.mean((all_vals > t).astype(int) == labels))
    priv_risk = best_priv_acc - 0.5

    # Attribution Gap
    ig_0 = ig_non[s_test == 0].mean(dim=0).detach().cpu().numpy()
    ig_1 = ig_non[s_test == 1].mean(dim=0).detach().cpu().numpy()
    attr_gap = np.linalg.norm(ig_0 - ig_1, ord=1)
    
    return acc, auc, eoo_gap, attr_gap, priv_risk

def run_simulation(scenario, num_clients, method, lp, rounds, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Resolve base path
    if scenario.startswith('cps_'):
        path = f'datasets_cps/{scenario}'
    elif scenario.startswith('steel_'):
        path = f'datasets_steel/{scenario}'
    else:
        path = f'datasets_strict/{scenario}'
    
    clients_data = []
    for i in range(num_clients):
        df = pd.read_csv(f'{path}/{scenario}_client_{i}.csv')
        clients_data.append({
            'X': df.drop(columns=['Target', 'Sensitive']).values.astype(np.float32), 
            'y': df['Target'].values.astype(np.float32), 
            's': df['Sensitive'].values.astype(np.int64)
        })
    test_df = pd.read_csv(f'{path}/{scenario}_TEST.csv')
    test_data = {
        'X': test_df.drop(columns=['Target', 'Sensitive']).values.astype(np.float32), 
        'y': test_df['Target'].values.astype(np.float32), 
        's': test_df['Sensitive'].values.astype(np.int64)
    }
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    global_model = TabularMLP().to(device)
    global_state = global_model.state_dict()
    X_tr = torch.tensor(np.concatenate([c['X'] for c in clients_data]), dtype=torch.float32).to(device)
    y_tr = torch.tensor(np.concatenate([c['y'] for c in clients_data]), dtype=torch.float32).view(-1, 1).to(device)
    X_te = torch.tensor(test_data['X'], dtype=torch.float32).to(device)
    y_te = torch.tensor(test_data['y'], dtype=torch.float32).view(-1, 1).to(device)
    s_te = torch.tensor(test_data['s'], dtype=torch.long).to(device)
    clients = [FedXParityClient(c['X'], c['y'], c['s'], i) for i, c in enumerate(clients_data)]
    
    for r in range(rounds):
        lr = 0.05 / (1 + 0.1 * r)
        local_states = [c.local_train(global_state, method, lp, lr, 3) for c in clients if len(c.X) > 0]
        new_state = {}
        for k in global_state.keys():
            avg_w = torch.stack([s[k] for s in local_states]).mean(dim=0)
            if method == 'dp-fedavg': avg_w += torch.randn_like(avg_w) * (0.01 / len(clients))
            new_state[k] = avg_w
        global_state = new_state
        global_model.load_state_dict(global_state)
    return evaluate_model(global_model, X_tr, y_tr, X_te, y_te, s_te)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=str, default='iid_10nodes')
    parser.add_argument('--clients', type=int, default=10)
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--seeds', type=int, default=3)
    args = parser.parse_args()
    methods = [('fedavg', 0.0), ('fedprox', 0.0), ('dp-fedavg', 0.0), ('epffl', 0.0), ('lgp-fl', 0.5), ('fedxparity', 1.0)]
    print(f"========== Strict Benchmark: {args.scenario} ==========")
    for m, lp in methods:
        res = [run_simulation(args.scenario, args.clients, m, lp, args.rounds, 42+s) for s in range(args.seeds)]
        avgs, stds = np.mean(res, axis=0), np.std(res, axis=0)
        print(f"\n--- {m.upper()} ---\nAcc: {avgs[0]:.4f} ± {stds[0]:.4f}\nAUC: {avgs[1]:.4f} ± {stds[1]:.4f}\nEoO: {avgs[2]:.4f} ± {stds[2]:.4f}\nGap: {avgs[3]:.4f} ± {stds[3]:.4f}\nPriv: {avgs[4]:.4f} ± {stds[4]:.4f}")
