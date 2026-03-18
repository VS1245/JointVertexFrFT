import torch
import torch.nn as nn
import numpy as np
import scipy.linalg
from sklearn.neighbors import NearestNeighbors

# --- 1. Modified Custom Autograd Function for Spectral Summation ---
class TrainableFRFT(torch.autograd.Function):
    """
    Creates a Fractional Fourier Transform matrix using the Spectral Summation:
    F^a = sum_{k=0}^{N-1} u_k * exp(-j * a * pi/2 * k) * u_k^H
    """

    @staticmethod
    def forward(ctx, alpha, eigenvectors):
        """
        Forward pass based on Image 1 (Eq. 2)
        eigenvectors: Tensor of shape (N, N) where each column is u_k
        """
        N = eigenvectors.shape[0]
        k = torch.arange(N, dtype=alpha.dtype, device=alpha.device)
        
        # Compute the fractional phase: exp(-j * alpha * pi/2 * k)
        # alpha corresponds to 'a' in the image
        phase = torch.exp(-1j * alpha * (np.pi / 2.0) * k)
        
        # F^a = U * diag(phase) * U^H
        # This is the matrix form of the summation in Eq. 2
        F_alpha = eigenvectors @ torch.diag(phase.to(torch.complex128)) @ eigenvectors.conj().T
        
        ctx.save_for_backward(alpha, eigenvectors, phase)
        return F_alpha

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass based on Image 2 (Eq. 3)
        The derivative involves multiplying the phase by (-j * pi/2 * k)
        """
        alpha, eigenvectors, phase = ctx.saved_tensors
        N = eigenvectors.shape[0]
        k = torch.arange(N, dtype=alpha.dtype, device=alpha.device)

        # 1. Compute dF_alpha / dalpha based on Eq. 3
        # Weight = -j * (pi/2) * k * exp(...)
        d_phase = (-1j * (np.pi / 2.0) * k) * phase
        
        # dF/da = U * diag(d_phase) * U^H
        dF_alpha_dalpha = eigenvectors @ torch.diag(d_phase.to(torch.complex128)) @ eigenvectors.conj().T

        # 2. Gradient for alpha: dot product of grad_output and dF/da
        grad_alpha = torch.sum(grad_output.conj() * dF_alpha_dalpha).real
        
        return grad_alpha, None

# --- 2. Modified Helper Functions ---

def get_dft_eigenvectors(D):
    """
    Returns the eigenvectors of the DFT matrix. 
    In FrFT literature, these are specifically the Discrete Hermite-Gaussian functions.
    """
    # For a standard implementation, we extract eigenvectors of the DFT matrix F
    F = get_F_matrix(D)
    _, V = torch.linalg.eig(F)
    return V.to(torch.complex128)

def get_F_matrix(D):
    m = torch.arange(D, dtype=torch.float64).view(-1, 1)
    n = torch.arange(D, dtype=torch.float64).view(1, -1)
    W_D_mn = torch.exp(-1j * 2 * np.pi * m * n / D)
    F = (1.0 / torch.sqrt(torch.tensor(D, dtype=torch.float64))) * W_D_mn
    return F.to(torch.complex128)

# --- 3. Modified JFRFFNet Layer ---
class JFRFFNet_Layer(nn.Module):
    def __init__(self, N, D, V_graph, V_time):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
        self.beta = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
        self.H = nn.Parameter(torch.full((N, D), 1.0, dtype=torch.complex128))

        # We store eigenvectors instead of T_base matrices
        self.register_buffer('V_graph', V_graph)
        self.register_buffer('V_time', V_time)
        
        self.trainable_frft = TrainableFRFT.apply

    def forward(self, X):
        if not X.is_complex():
            X = X.to(torch.complex128)

        # Generate matrices using the spectral summation formula
        F_g_alpha = self.trainable_frft(self.alpha, self.V_graph)
        F_beta = self.trainable_frft(self.beta, self.V_time)
        
        # Mapping -> Filtering -> Reconstruction
        X_1 = torch.einsum('ik,bkj,jl->bil', F_g_alpha, X, F_beta.T)
        X_2 = self.H * X_1
        
        F_g_neg_alpha = self.trainable_frft(-self.alpha, self.V_graph)
        F_beta_neg = self.trainable_frft(-self.beta, self.V_time)
        
        X_3 = torch.einsum('ik,bkj,jl->bil', F_g_neg_alpha, X_2, F_beta_neg.T)
        return torch.relu(X_3.real)

# --- 4. Updated Main Model Wrapper ---
class JFRFFNet(nn.Module):
    def __init__(self, N, D, Z, num_layers=3):
        super().__init__()
        
        # 1. Graph Eigenvectors (keeping your Graph FRFT logic)
        eigenvalues, V_graph = np.linalg.eig(Z.detach().cpu().numpy())
        V_graph = torch.from_numpy(V_graph).to(torch.complex128)
        
        # 2. Time Eigenvectors (Discrete Hermite-Gaussian / DFT Eigenvectors)
        V_time = get_dft_eigenvectors(D)

        self.layers = nn.ModuleList([
            JFRFFNet_Layer(N, D, V_graph, V_time) for _ in range(num_layers)
        ])

    def forward(self, X):
        for layer in self.layers:
            X = layer(X)
        return X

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