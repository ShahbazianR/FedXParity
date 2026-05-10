import numpy as np
from scipy.spatial.distance import pdist, cdist, squareform

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -15, 15)))

def compute_attributions(X, w):
    """
    Computes feature attributions using a simplified version of Integrated Gradients 
    for Logistic Regression. For f(x) = sigmoid(w^T x), the gradient is 
    f(x)(1-f(x))w. IG essentially scales this by the input.
    """
    preds = sigmoid(X @ w)
    # Gradient of output w.r.t input x_i is preds[i]*(1-preds[i]) * w
    # Simplified IG: (x - baseline) * integral(grad). 
    # For linear models, IG is often proportional to x * w.
    grads = (preds * (1 - preds)).reshape(-1, 1) * w.reshape(1, -1)
    return X * grads

def gaussian_kernel(X, Y, sigma=1.0):
    """Computes the Gaussian RBF kernel matrix."""
    dist_sq = cdist(X, Y, 'sqeuclidean')
    return np.exp(-dist_sq / (2 * sigma**2))

def mmd_squared(A0, A1, sigma=1.0):
    """Unbiased empirical estimate of the squared MMD."""
    m, n = len(A0), len(A1)
    if m < 2 or n < 2: return 0.0
    
    k_00 = gaussian_kernel(A0, A0, sigma)
    k_11 = gaussian_kernel(A1, A1, sigma)
    k_01 = gaussian_kernel(A0, A1, sigma)
    
    # Exclude diagonal for unbiased estimate
    mmd = (np.sum(k_00) - np.trace(k_00)) / (m * (m - 1)) + \
          (np.sum(k_11) - np.trace(k_11)) / (n * (n - 1)) - \
          2 * np.mean(k_01)
    return max(0, mmd)

class FedXParityClient:
    def __init__(self, X, y, s, client_id):
        self.X, self.y, self.s = X, y, s
        self.client_id = client_id
        self.X0 = X[s == 0]
        self.X1 = X[s == 1]
        self.y0 = y[s == 0]
        self.y1 = y[s == 1]

    def local_train(self, w_global, lambda_fair, lr, epochs):
        w = w_global.copy()
        n = len(self.y)
        
        for _ in range(epochs):
            # Task Gradient (Cross-Entropy) with Clipping
            z = np.clip(self.X @ w, -10, 10)
            preds = sigmoid(z)
            grad_task = self.X.T @ (preds - self.y) / n
            
            # Explanatory Parity Regularizer Gradient (Numerical approximation)
            grad_mmd = np.zeros_like(w)
            if lambda_fair > 0 and len(self.X0) > 2 and len(self.X1) > 2:
                eps = 1e-4
                for i in range(len(w)):
                    w_plus = w.copy(); w_plus[i] += eps
                    w_minus = w.copy(); w_minus[i] -= eps
                    
                    mmd_p = mmd_squared(compute_attributions(self.X0, w_plus), 
                                        compute_attributions(self.X1, w_plus), sigma=0.5)
                    mmd_m = mmd_squared(compute_attributions(self.X0, w_minus), 
                                        compute_attributions(self.X1, w_minus), sigma=0.5)
                    grad_mmd[i] = (mmd_p - mmd_m) / (2 * eps)
            
            # Update with Gradient Clipping
            total_grad = grad_task + lambda_fair * np.clip(grad_mmd, -1, 1)
            w -= lr * total_grad
            w = np.clip(w, -2, 2)
        return w

def run_simulation(num_clients=10, lambda_fair=0.1, rounds=20, non_iid_alpha=None, verbose=True):
    np.random.seed(42) # For reproducibility
    if verbose:
        print(f"Starting Simulation: Clients={num_clients}, Lambda={lambda_fair}, Non-IID={non_iid_alpha}")
    
    # Generate Synthetic ACS-like Data
    D = 10
    total_n = 2000
    X_all = np.random.randn(total_n, D)
    X_all = (X_all - np.mean(X_all, axis=0)) / np.std(X_all, axis=0)
    
    # Inject bias: group 0 has lower correlation with target
    s_all = np.random.binomial(1, 0.5, total_n)
    true_w = np.random.randn(D) * 0.1 # Very small weights for ground truth
    logits = np.clip(X_all @ true_w + (s_all * 0.2), -10, 10)
    y_all = np.random.binomial(1, sigmoid(logits))
    
    # Partition Data
    clients = []
    indices = np.random.permutation(total_n)
    chunks = np.array_split(indices, num_clients)

    for i in range(num_clients):
        idx = chunks[i]
        clients.append(FedXParityClient(X_all[idx], y_all[idx], s_all[idx], i))

    # Global Training Loop
    w_global = np.random.randn(D) * 0.01
    for r in range(rounds):
        local_ws = []
        for client in clients:
            w_new = client.local_train(w_global, lambda_fair, lr=0.01, epochs=5)
            local_ws.append(w_new)
        w_global = np.mean(local_ws, axis=0)
        
        # Periodic Evaluation
        z_eval = np.clip(X_all @ w_global, -10, 10)
        preds_global = sigmoid(z_eval)
        acc = np.mean((preds_global > 0.5) == y_all)
        attr0 = compute_attributions(X_all[s_all==0], w_global)
        attr1 = compute_attributions(X_all[s_all==1], w_global)
        attr_gap = np.linalg.norm(np.mean(attr0, axis=0) - np.mean(attr1, axis=0), 1)
        
        if verbose and r % 5 == 0:
            print(f"Round {r}: Acc={acc:.4f}, AttrGap={attr_gap:.4f}")

    return acc, attr_gap

if __name__ == "__main__":
    lambdas = [0.0, 0.1, 0.5, 1.0, 5.0]
    results = []
    
    print(f"{'Lambda':<10} | {'Accuracy':<10} | {'AttrGap':<10}")
    print("-" * 35)
    
    for l_fair in lambdas:
        acc, attr_gap = run_simulation(num_clients=10, lambda_fair=l_fair, rounds=11, non_iid_alpha=None, verbose=False)
        results.append((l_fair, acc, attr_gap))
        print(f"{l_fair:<10} | {acc:<10.4f} | {attr_gap:<10.4f}")
