import torch
import torch.nn as nn
import numpy as np
import scipy.linalg # Needed for the matrix logarithm
import numpy as np
from sklearn.neighbors import NearestNeighbors

# --- 1. Custom Autograd Function ---
# This is the "magic." It tells PyTorch how to compute the
# gradient for our custom matrix-generating function.

class TrainableFRFT(torch.autograd.Function):
    """
    Creates a Fractional Fourier Transform matrix F_alpha = exp(alpha * T_base).
    This function defines the custom backward pass to compute the
    gradient with respect to the parameter 'alpha'.
    """

    @staticmethod
    def forward(ctx, alpha, T_base):
        """
        Forward pass: F_alpha = matrix_exp(alpha * T_base)
        """
        # [cite: 76, 81] The derivative equations imply the form F = exp(alpha*T)
        F_alpha = torch.matrix_exp(alpha * T_base)
        
        # Save tensors needed for the backward pass
        ctx.save_for_backward(alpha, T_base, F_alpha)
        return F_alpha

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass: Computes the gradient of the loss w.r.t. 'alpha'
        grad_output is the upstream gradient (dL/dF_alpha)
        """
        alpha, T_base, F_alpha = ctx.saved_tensors

        # Chain rule: dL/dalpha = sum( (dL/dF_alpha) * (dF_alpha/dalpha) )
        
        # 1. Compute dF_alpha / dalpha
        # This is the derivative of the matrix exponential:
        # d/da[exp(a*T)] = T * exp(a*T) = T @ F_alpha
        # (or F_alpha @ T, since they commute)
        # This matches the paper's derivative definitions [cite: 76, 81]
        dF_alpha_dalpha = T_base @ F_alpha

        # 2. Compute the gradient for alpha
        # We sum the contributions of all elements in the matrix gradient
        # This is the dot product of the two matrices
        grad_alpha = torch.sum(grad_output.conj() * dF_alpha_dalpha).real
        
        # Return gradients for each input of forward()
        # grad for alpha, no grad for T_base (it's a constant)
        return grad_alpha, None

# --- 2. Helper Functions to get T_base matrices ---

def get_T_g(Z, V, V_inv):
    """
    Computes the GFRFT base matrix T_tilde from Eq. 1 & 2 [cite: 75, 76]
    T_tilde = -j*(pi/2) * (pi*(D_G^2 + F_G*D_G^2*F_G_inv) - 0.5*I_N)
    """
    N = Z.shape[0]
    I = torch.eye(N, dtype=torch.complex128, device=Z.device)
    
    # F_G = V_inv
    F_G = V_inv
    
    # Calculate D_G^2 using the *correct* formula from the text 
    # D_G^2 = (1 / 2pi) * ( (2j/pi) * log(F_G) + (1/2)*I_N )
    
    # We must use the matrix logarithm, not element-wise log
    # scipy.linalg.logm is robust for this.
    F_G_np = F_G.detach().cpu().numpy()
    log_F_G = torch.from_numpy(scipy.linalg.logm(F_G_np)).to(Z.device)

    D_G2 = (1.0 / (2 * np.pi)) * ((2j / np.pi) * log_F_G + 0.5 * I) # 
    
    # Calculate T_tilde 
    T_g_base = np.pi * (D_G2 + F_G @ D_G2 @ V - 0.5 * I) # Note: F_G_inv = V
    T_g = -1j * (np.pi / 2.0) * T_g_base
    
    return T_g

def get_F_matrix(D):
    """
    Computes the D-point unitary Discrete Fourier Transform (DFT) matrix F.
    
    Formula: F_mn = (1/sqrt(D)) * W_D^(mn)
    where W_D = exp(-j * 2 * pi / D)
    """
    # 1. Create the m and n grids: m=[[0],[1]..[D-1]], n=[[0,1..D-1]]
    m = torch.arange(D, dtype=torch.float64).view(-1, 1)
    n = torch.arange(D, dtype=torch.float64).view(1, -1)
    
    # 2. Calculate the exponent (mn)
    mn = m * n
    
    # 3. Calculate W_D^(mn)
    W_D_mn = torch.exp(-1j * 2 * np.pi * mn / D)
    
    # 4. Multiply by (1 / sqrt(D))
    F = (1.0 / torch.sqrt(torch.tensor(D, dtype=torch.float64))) * W_D_mn
    
    return F.to(torch.complex128)

def get_U_matrix(D):
    """
    Computes the diagonal matrix U.
    Formula: U_nn = sqrt(D/pi) * sin((pi/D) * n)
    """
    n = torch.arange(D, dtype=torch.float64)
    diagonal_vals = np.sqrt(D / (np.pi)) * torch.sin((np.pi / D) * n)
    U = torch.diag(diagonal_vals)
    return U.to(torch.complex128)

def get_D_matrix(D):
    """
    Computes the discrete differentiation operator D.
    
    Formula: D = F_inv * U * F
    """
    # 1. Get the U matrix
    U = get_U_matrix(D)
    
    # 2. Get the DFT matrix F
    F = get_F_matrix(D)
    
    # 3. Get the inverse of F. Since F is unitary, F_inv = F.H
    # (F.H is the conjugate transpose)
    F_inv = F.H
    
    # 4. Calculate D = F_inv @ U @ F
    D_matrix = F_inv @ U @ F
    
    return D_matrix

def get_T_f(D):
    """
    Computes the DFRFT base matrix T from Eq. 3 & 4 [cite: 80, 81]
    T = -j*(pi/2) * (pi*(U^2 + D^2) - 0.5*I_N)
    
    !!! PLACEHOLDER !!!
    The paper does NOT define U^2 and D^2.
    """
    # print("Warning: Using placeholder matrices for U^2 and D^2 in get_T_f(D).")
    I = torch.eye(D, dtype=torch.complex128)
    
    # Placeholder U^2 and D^2 matrices
    # A real implementation would get these from refs [18]-[20]
    # U_2_placeholder = torch.randn(D, D, dtype=torch.complex128)
    # D_2_placeholder = torch.randn(D, D, dtype=torch.complex128)

    U = get_U_matrix(D)
    D_ = get_D_matrix(D)
    
    # Calculate T 
    T_f_base = np.pi * (U@U + D_@D_) - 0.5 * I
    T_f = -1j * (np.pi / 2.0) * T_f_base
    
    return T_f

# --- 3. The JFRFFNet Layer (Trainable Version) ---
class JFRFFNet_Layer(nn.Module):
    def __init__(self, N, D, T_g, T_f):
        super().__init__()
        self.N = N
        self.D = D

        # 1. Learnable parameters
        self.alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
        self.beta = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
        self.H = nn.Parameter(torch.full((N, D), 1.0, dtype=torch.complex128))

        # 2. Register T_base matrices as non-parameter buffers
        self.register_buffer('T_g', T_g)
        self.register_buffer('T_f', T_f)
        
        # 3. Get the custom autograd function
        self.trainable_frft = TrainableFRFT.apply

    def forward(self, X):
        """
        X: Input signal sample (Batch, N, D)
        """
        if not X.is_complex():
            X = X.to(torch.complex128)

        # --- 1. Get Transform Matrices ---
        # This now calls our custom autograd function
        F_g_alpha = self.trainable_frft(self.alpha, self.T_g)
        F_beta = self.trainable_frft(self.beta, self.T_f)
        
        # --- 2. Feature Mapping [cite: 119] ---
        # X_1 = F_G^alpha * X * (F^beta)^T
        X_1 = torch.einsum('ik,bkj,jl->bil', F_g_alpha, X, F_beta.T)

        # --- 3. Feature Filtering [cite: 146] ---
        # X_2 = H (element-wise) X_1
        X_2 = self.H * X_1

        # --- 4. Feature Reconstruction [cite: 148] ---
        # Get inverse matrices by using negative alpha/beta
        F_g_neg_alpha = self.trainable_frft(-self.alpha, self.T_g)
        F_beta_neg = self.trainable_frft(-self.beta, self.T_f)
        
        # X_3 = F_G^(-alpha) * X_2 * (F^(-beta))^T
        X_3 = torch.einsum('ik,bkj,jl->bil', F_g_neg_alpha, X_2, F_beta_neg.T)

        # --- 5. Output ---
        output = torch.relu(X_3.real)
        
        return output

# --- 4. The Full JFRFFNet Model (Trainable Version) ---
class JFRFFNet(nn.Module):
    def __init__(self, N, D, Z, num_layers=3):
        super().__init__()
        
        if not Z.is_complex():
            Z = Z.to(torch.complex128)

        # Pre-compute GFT components
        try:
            eigenvalues, V = np.linalg.eig(Z.detach().cpu().numpy())
            V = torch.from_numpy(V).to(Z.device)
            V_inv = torch.from_numpy(np.linalg.inv(V.detach().cpu().numpy())).to(Z.device)
        except np.linalg.LinAlgError:
            print("Eigendecomposition failed. Using identity matrices.")
            V = torch.eye(N, dtype=torch.complex128, device=Z.device)
            V_inv = torch.eye(N, dtype=torch.complex128, device=Z.device)
            
        # Pre-compute the T_base matrices
        T_g = get_T_g(Z, V, V_inv).to(Z.device)
        T_f = get_T_f(D).to(Z.device)

        # Stack layers
        self.layers = nn.ModuleList([
            JFRFFNet_Layer(N, D, T_g, T_f) for _ in range(num_layers)
        ])
        
        # Show parameters
        print("Model Initialized. Learnable parameters (per layer):")
        print(f"  alpha (initial): {self.layers[0].alpha.item()}")
        print(f"  beta (initial): {self.layers[0].beta.item()}")
        print(f"  H shape: {self.layers[0].H.shape}")

    def forward(self, X):
        for layer in self.layers:
            X = layer(X)
        return X

def train(model, noisy_signal, clean_signal, num_epochs=100, learning_rate=0.001):
        
    # 4. Optimizer and Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_fn = nn.MSELoss() # [cite: 162]
    # 5. --- Training Loop ---
    num_epochs = 100
    print(f"\n--- Running training for {num_epochs} epochs ---")

    for epoch in range(num_epochs):
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        denoised_signal = model(noisy_signal)
        
        # Compute loss
        loss = loss_fn(denoised_signal, clean_signal)
        
        # --- Backward pass ---
        loss.backward()
        
        # Update parameters
        optimizer.step()
        
        # Print progress
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")

    print("\n--- Training complete ---")

    print(f"Final Loss: {loss.item():.4f}")
    print("\nFinal Parameters (Layer 0):")
    print(f"  Alpha: {model.layers[0].alpha.item():.4f}")
    print(f"  Beta: {model.layers[0].beta.item():.4f}")

if __name__ == '__main__':
    N = 20        # Number of nodes (smaller for faster example)
    D = 6         # Time series length [cite: 156]
    BATCH_SIZE = 4
    
    # 1. Create a placeholder Graph Shift Operator
    Z = torch.randn(N, N)
    
    # 2. Create the model
    model = JFRFFNet(N=N, D=D, Z=Z, num_layers=3)
    
    # 3. Create dummy data
    noisy_signal = torch.randn(BATCH_SIZE, N, D, dtype=torch.float64)
    clean_signal = torch.randn(BATCH_SIZE, N, D, dtype=torch.float64) # Target
    train(model, noisy_signal, clean_signal, num_epochs=50, learning_rate=0.001)