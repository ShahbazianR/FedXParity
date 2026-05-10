import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# ==========================================
# 1. Model Architecture
# ==========================================
class TabularMLP(nn.Module):
    def __init__(self, input_dim):
        super(TabularMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1) # Output raw logits for BCEWithLogitsLoss
        )

    def forward(self, x):
        return self.net(x)

# ==========================================
# 2. Explanatory Fairness Components
# ==========================================
def compute_integrated_gradients(inputs, model, steps=20):
    """
    Computes Integrated Gradients.
    Returns a tensor of the same shape as inputs, representing feature attributions.
    Must maintain the computational graph to allow backpropagation through the IG process.
    """
    baseline = torch.zeros_like(inputs)
    # alphas shape: (steps, 1, 1) for broadcasting over (batch, features)
    alphas = torch.linspace(0, 1, steps=steps, device=inputs.device).view(-1, 1, 1)
    
    # Path of interpolated inputs: (steps, batch, features)
    path = baseline.unsqueeze(0) + alphas * (inputs.unsqueeze(0) - baseline.unsqueeze(0))
    path.requires_grad_(True)
    
    # Forward pass on all interpolated points
    # Reshape to (steps * batch, features) for the model, then back
    steps_x_batch, features = path.shape[0] * path.shape[1], path.shape[2]
    preds = model(path.reshape(steps_x_batch, features)).reshape(path.shape[0], path.shape[1], 1)
    
    # Compute gradients of predictions w.r.t interpolated inputs
    grads = torch.autograd.grad(
        outputs=preds,
        inputs=path,
        grad_outputs=torch.ones_like(preds),
        create_graph=True, # CRITICAL: Allows backprop through the gradient computation
        retain_graph=True
    )[0]
    
    # Average gradients along the path (dim=0)
    avg_grads = grads.mean(dim=0)
    
    # Integrated Gradients = (input - baseline) * average_gradient
    ig = (inputs - baseline) * avg_grads
    return ig

def rbf_kernel(X, Y, sigma=1.0):
    """Computes the Gaussian RBF kernel matrix between X and Y."""
    X_sqnorms = torch.sum(X**2, dim=1, keepdim=True)
    Y_sqnorms = torch.sum(Y**2, dim=1, keepdim=True)
    dist_sq = X_sqnorms - 2 * torch.mm(X, Y.t()) + Y_sqnorms.t()
    return torch.exp(-dist_sq / (2 * sigma**2))

def mmd_loss(X, Y, sigma=1.0):
    """Computes the Maximum Mean Discrepancy between two samples X and Y."""
    if len(X) == 0 or len(Y) == 0:
        return torch.tensor(0.0, device=X.device, requires_grad=True)
    
    XX = rbf_kernel(X, X, sigma)
    YY = rbf_kernel(Y, Y, sigma)
    XY = rbf_kernel(X, Y, sigma)
    
    return XX.mean() + YY.mean() - 2 * XY.mean()

# ==========================================
# 3. Federated Learning Engine
# ==========================================
class FedXParityClient:
    def __init__(self, X, y, s, client_id):
        # Convert to PyTorch tensors
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        self.s = torch.tensor(s, dtype=torch.long)
        self.client_id = client_id
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.X, self.y, self.s = self.X.to(self.device), self.y.to(self.device), self.s.to(self.device)

    def local_train(self, global_model_state, input_dim, method, lambda_param, lr, epochs, batch_size=64):
        model = TabularMLP(input_dim).to(self.device)
        model.load_state_dict(global_model_state)
        
        # Save a clone of the global weights for FedProx
        global_weights = [p.clone().detach() for p in model.parameters()]
        
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss(reduction='none') # Use none to allow group splitting
        
        model.train()
        n_samples = len(self.X)
        
        # EPFFL adaptive local epochs (simplified proxy: clients with higher loss train more)
        if method == 'epffl':
            with torch.no_grad():
                initial_loss = criterion(model(self.X), self.y).mean().item()
            # If loss is high, train for 2 epochs instead of 1
            if initial_loss > 0.6:
                epochs = min(epochs + 1, 3)

        for epoch in range(epochs):
            permutation = torch.randperm(n_samples)
            for i in range(0, n_samples, batch_size):
                indices = permutation[i:i+batch_size]
                X_b, y_b, s_b = self.X[indices], self.y[indices], self.s[indices]
                
                optimizer.zero_grad()
                
                # 1. Base Task Loss
                logits = model(X_b)
                individual_losses = criterion(logits, y_b)
                task_loss = individual_losses.mean()
                total_loss = task_loss
                
                # 2. Method-Specific Regularization
                if method == 'fedprox':
                    proximal_term = 0.0
                    for p, g_p in zip(model.parameters(), global_weights):
                        proximal_term += ((p - g_p)**2).sum()
                    total_loss += (lambda_param / 2) * proximal_term
                    
                elif method == 'lgp-fl':
                    mask_0 = (s_b == 0)
                    mask_1 = (s_b == 1)
                    if mask_0.sum() > 0 and mask_1.sum() > 0:
                        loss_0 = individual_losses[mask_0].mean()
                        loss_1 = individual_losses[mask_1].mean()
                        # Loss Gap Parity: penalize the squared difference in group losses
                        total_loss += lambda_param * ((loss_0 - loss_1)**2)
                        
                elif method == 'fedxparity':
                    fair_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
                    mask_0 = (s_b == 0)
                    mask_1 = (s_b == 1)
                    if mask_0.sum() > 1 and mask_1.sum() > 1:
                        ig_all = compute_integrated_gradients(X_b, model, steps=5)
                        ig_0 = ig_all[mask_0]
                        ig_1 = ig_all[mask_1]
                        fair_loss = mmd_loss(ig_0, ig_1, sigma=0.5)
                    total_loss += lambda_param * fair_loss
                
                # Backpropagate
                total_loss.backward()
                
                # Clip gradients for stability (and mandatory for DP-FedAvg)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
        return model.state_dict()

# ==========================================
# 4. Simulation Execution
# ==========================================
import pandas as pd
import os

def load_federated_dataset(dataset_dir, scenario_prefix, num_clients):
    """Loads federated data from CSV files."""
    clients_data = []
    
    # Load client data
    for i in range(num_clients):
        file_path = os.path.join(dataset_dir, f"{scenario_prefix}_client_{i}.csv")
        df = pd.read_csv(file_path)
        
        y = df['Target'].astype(float).values
        s = (df['Sensitive'] == 1).astype(int).values
        X = df.drop(columns=['Target', 'Sensitive']).astype(float).values
        
        clients_data.append({'X': X, 'y': y, 's': s})
        
    # Load test data
    test_path = os.path.join(dataset_dir, f"{scenario_prefix}_TEST.csv")
    test_df = pd.read_csv(test_path)
    
    test_y = test_df['Target'].astype(float).values
    test_s = (test_df['Sensitive'] == 1).astype(int).values
    test_X = test_df.drop(columns=['Target', 'Sensitive']).astype(float).values
    
    test_data = {'X': test_X, 'y': test_y, 's': test_s}
    
    return clients_data, test_data

def evaluate_global_model(model, X_train, y_train, s_train, X_test, y_test, s_test):
    model.eval()
    with torch.no_grad():
        # Test Accuracy
        logits_test = model(X_test)
        preds_test = (torch.sigmoid(logits_test) > 0.5).float()
        acc = (preds_test == y_test).float().mean().item()
        
        # Privacy Risk (MIA Proxy)
        # Simple threshold attack: assume members have lower loss than non-members
        criterion = nn.BCEWithLogitsLoss(reduction='none')
        
        loss_train = criterion(model(X_train), y_train)
        loss_test = criterion(logits_test, y_test)
        
        # Attack advantage = TPR - FPR
        # We find an optimal threshold on the combined losses to distinguish member vs non-member
        all_losses = torch.cat([loss_train, loss_test]).cpu().numpy()
        labels = np.concatenate([np.ones(len(loss_train)), np.zeros(len(loss_test))]) # 1=Member, 0=Non-member
        
        # Simple sweep to find best accuracy for the attacker
        best_attack_acc = 0.5
        thresholds = np.linspace(all_losses.min(), all_losses.max(), 50)
        for t in thresholds:
            attack_preds = (all_losses < t).astype(int)
            attack_acc = np.mean(attack_preds == labels)
            if attack_acc > best_attack_acc:
                best_attack_acc = attack_acc
                
        # Advantage = Attack Accuracy - 0.5 (random guessing)
        privacy_risk = best_attack_acc - 0.5

    
    # Calculate Attribution Gap
    model.train() # Need train mode/gradients for IG
    ig_all = compute_integrated_gradients(X_test, model, steps=10)
    ig_0 = ig_all[s_test == 0]
    ig_1 = ig_all[s_test == 1]
    
    if len(ig_0) == 0 or len(ig_1) == 0:
        attr_gap = 0.0
    else:
        ig_0_mean = ig_0.mean(dim=0).detach().cpu().numpy()
        ig_1_mean = ig_1.mean(dim=0).detach().cpu().numpy()
        attr_gap = np.linalg.norm(ig_0_mean - ig_1_mean, ord=1)
        
    return acc, attr_gap, privacy_risk

def run_pytorch_simulation(dataset_dir, scenario_prefix, num_clients=10, method='fedavg', lambda_param=0.1, rounds=10, verbose=True):
    clients_data, test_data = load_federated_dataset(dataset_dir, scenario_prefix, num_clients)
    input_dim = clients_data[0]['X'].shape[1]
    
    clients = []
    for i, c_data in enumerate(clients_data):
        clients.append(FedXParityClient(c_data['X'], c_data['y'], c_data['s'], i))
        
    # Global Model Init
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    global_model = TabularMLP(input_dim).to(device)
    global_state = global_model.state_dict()
    
    # Reconstruct full train data for Privacy Evaluation proxy
    X_train_full = np.concatenate([c['X'] for c in clients_data])
    y_train_full = np.concatenate([c['y'] for c in clients_data])
    S_train_full = np.concatenate([c['s'] for c in clients_data])
    
    # Eval Data preparation
    X_tr_t = torch.tensor(X_train_full, dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_train_full, dtype=torch.float32).view(-1, 1).to(device)
    s_tr_t = torch.tensor(S_train_full, dtype=torch.long).to(device)
    
    X_te_t = torch.tensor(test_data['X'], dtype=torch.float32).to(device)
    y_te_t = torch.tensor(test_data['y'], dtype=torch.float32).view(-1, 1).to(device)
    s_te_t = torch.tensor(test_data['s'], dtype=torch.long).to(device)
    
    if verbose:
        print(f"Starting PyTorch Simulation: Scenario={scenario_prefix}, Clients={num_clients}, Method={method}, Lambda/Mu={lambda_param}")
    
    final_acc, final_gap, final_priv = 0, 0, 0
    for r in range(rounds):
        local_states = []
        for client in clients:
            local_state = client.local_train(global_state, input_dim, method, lambda_param, lr=0.01, epochs=1)
            local_states.append(local_state)
            
        # FedAvg Aggregation
        new_global_state = {}
        for key in global_state.keys():
            avg_weight = torch.stack([state[key] for state in local_states]).mean(dim=0)
            
            # DP-FedAvg: Add Gaussian noise to the aggregated update
            if method == 'dp-fedavg':
                noise = torch.randn_like(avg_weight) * 0.05 # Sigma=0.05 for demonstration
                avg_weight += noise
                
            new_global_state[key] = avg_weight
            
        global_state = new_global_state
        global_model.load_state_dict(global_state)
        
        acc, attr_gap, privacy_risk = evaluate_global_model(global_model, X_tr_t, y_tr_t, s_tr_t, X_te_t, y_te_t, s_te_t)
        final_acc, final_gap, final_priv = acc, attr_gap, privacy_risk
        if verbose:
            print(f"Round {r+1:02d}: Acc={acc:.4f}, AttrGap={attr_gap:.4f}, PrivacyRisk={privacy_risk:.4f}")
            
    return final_acc, final_gap, final_priv

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="FedXParity Simulation Engine")
    parser.add_argument('--dataset_dir', type=str, default='../datasets', help='Directory containing the CSVs')
    parser.add_argument('--scenario', type=str, default='iid_10nodes', help='Scenario prefix')
    parser.add_argument('--clients', type=int, default=10, help='Number of clients in the scenario')
    parser.add_argument('--rounds', type=int, default=3, help='Number of federated communication rounds')
    
    args = parser.parse_args()
    
    methods = [
        ('fedavg', 0.0),
        ('fedprox', 0.1),
        ('dp-fedavg', 0.0),
        ('epffl', 0.0),
        ('lgp-fl', 0.5),
        ('fedxparity', 1.0)
    ]
    
    results = {}
    print(f"========== Running Benchmark: {args.scenario} ({args.clients} nodes) ==========")
    for m, param in methods:
        print(f"\n--- Method: {m.upper()} ---")
        acc, gap, priv = run_pytorch_simulation(
            dataset_dir=args.dataset_dir, 
            scenario_prefix=args.scenario, 
            num_clients=args.clients, 
            method=m,
            lambda_param=param, 
            rounds=args.rounds, 
            verbose=False
        )
        results[m] = (acc, gap, priv)
    
    print("\n" + "=" * 60)
    print(f"Summary for {args.scenario}:")
    print(f"{'Method':<12} | {'Accuracy':<10} | {'AttrGap':<10} | {'Privacy Risk'}")
    print("-" * 60)
    for m in results:
        acc, gap, priv = results[m]
        print(f"{m.upper():<12} | {acc:<10.4f} | {gap:<10.4f} | {priv:<10.4f}")
    print("=" * 60)
