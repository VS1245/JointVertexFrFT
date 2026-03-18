
import xarray as xr
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import lil_matrix, csc_matrix
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# --- Import from your other files ---
from jfrffnet import JFRFFNet
from GraphShiftOperator import calculate_shift_operators

# --- 1. HELPER FUNCTIONS ---
def add_noise_by_snr(clean_signal, snr_db):
    print(f"Adding noise for target SNR: {snr_db} dB")
    signal_power = np.mean(clean_signal**2)
    signal_power_linear = 10**(snr_db / 10)
    noise_power = signal_power / signal_power_linear
    noise = np.random.normal(0, np.sqrt(noise_power), clean_signal.shape)
    return clean_signal + noise

def calculate_snr(clean, denoised):
    if isinstance(clean, torch.Tensor):
        clean = clean.cpu().numpy()
    if isinstance(denoised, torch.Tensor):
        denoised = denoised.cpu().numpy()
    signal_power = np.sum(clean**2)
    noise_power = np.sum((clean - denoised)**2)
    if noise_power == 0:
        return float('inf')
    snr = 10 * np.log10(signal_power / noise_power)
    return snr

def create_samples(data, D):
    N, T_total = data.shape
    M = T_total - D + 1
    samples = np.zeros((M, N, D))
    for i in range(M):
        samples[i] = data[:, i:i+D]
    return torch.tensor(samples, dtype=torch.float64)

# --- 2. DATA LOADING (MODIFIED FOR SAMPLING) ---

def load_and_prepare_data(nc_file_path, num_nodes_to_sample):
    """
    Loads a gridded NetCDF file, flattens it, and then
    randomly samples 'num_nodes_to_sample' nodes.
    """
    print(f"Loading NetCDF file: {nc_file_path}...")
    ds = xr.open_dataset(nc_file_path)

    lat_coords = ds.lat.values
    lon_coords = ds.lon.values
    time_stamps = ds.time.values
    
    T = len(time_stamps)
    N_lat = len(lat_coords)
    N_lon = len(lon_coords)
    N_full = N_lat * N_lon
    
    print(f"Original grid dimensions: T={T}, Lat={N_lat}, Lon={N_lon}")
    print(f"Total nodes on full grid: {N_full}")

    # --- Load Full Grid ---
    lon_grid, lat_grid = np.meshgrid(lon_coords, lat_coords)
    M_full = np.stack([lat_grid.ravel(), lon_grid.ravel()], axis=1)

    sst_data = ds.sst.values
    X_full_T_N = sst_data.reshape(T, N_full)
    X_full = X_full_T_N.T
    
    if np.isnan(X_full).any():
        print("Handling missing values (NaNs)...")
        node_means = np.nanmean(X_full, axis=1, keepdims=True)
        is_nan = np.isnan(X_full)
        X_full[is_nan] = np.broadcast_to(node_means, X_full.shape)[is_nan]
    
    # --- *** NEW: Downsample the data *** ---
    print(f"Randomly sampling {num_nodes_to_sample} nodes from the grid...")
    
    # Get random indices to sample
    sample_indices = np.random.choice(N_full, num_nodes_to_sample, replace=False)
    
    # Select the sampled coordinates and signal
    M_sampled = M_full[sample_indices]
    X_sampled = X_full[sample_indices, :]
    
    print("Data extraction and sampling complete.")
    return X_sampled, M_sampled, time_stamps

def create_weighted_adjacency_matrix(M, k=5):
    """
    Creates a sparse, weighted adjacency matrix from coordinates
    using k-NN and a Gaussian kernel.
    """
    N = M.shape[0]
    print(f"Building {k}-NN graph for {N} nodes...")
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm='auto', n_jobs=-1).fit(M)
    dists, indices = nn.kneighbors(M)

    neighbor_dists = dists[:, 1:]
    neighbor_indices = indices[:, 1:]

    sigma = np.mean(neighbor_dists)
    sigma_squared = sigma**2
    print(f"Calculated sigma: {sigma:.4f}")

    W = lil_matrix((N, N))

    for i in tqdm(range(N), desc="Building Sparse Adjacency Matrix"):
        k_indices = neighbor_indices[i]
        k_dists = neighbor_dists[i]
        
        for j_idx in range(k):
            j = k_indices[j_idx]
            dist_ij_squared = k_dists[j_idx]**2
            weight = np.exp(-dist_ij_squared / sigma_squared)
            W[i, j] = weight
            W[j, i] = weight
            
    print("Symmetrizing matrix...")
    W = W.tocsc()
    W = W.maximum(W.T) # Use sparse-aware maximum
    
    print("Sparse adjacency matrix 'W' created successfully.")
    return W

# --- 3. TRAINING & EVALUATION FUNCTIONS ---

def train_model(model, train_loader, val_loader, num_epochs, learning_rate, weight_decay, device):
    criterion = nn.MSELoss() 
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay) 
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for noisy_batch, clean_batch in train_loader:
            noisy_batch, clean_batch = noisy_batch.to(device), clean_batch.to(device)
            
            optimizer.zero_grad()
            denoised_batch = model(noisy_batch)
            loss = criterion(denoised_batch, clean_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for noisy_batch, clean_batch in val_loader:
                noisy_batch, clean_batch = noisy_batch.to(device), clean_batch.to(device)
                denoised_batch = model(noisy_batch)
                loss = criterion(denoised_batch, clean_batch)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss

    print("Training finished.")

    print("\n--- Weight Change Summary ---")
    for i, layer in enumerate(model.layers):
        h_min = torch.min(layer.H.real).item()
        h_max = torch.max(layer.H.real).item()
        print(f"Layer {i} Filter Range: [{h_min:.4f}, {h_max:.4f}]")
    
def evaluate_model(model, test_loader, device):
    model.eval()
    all_denoised = []
    all_clean = []
    with torch.no_grad():
        for noisy_batch, clean_batch in test_loader:
            noisy_batch = noisy_batch.to(device)
            denoised_batch = model(noisy_batch)
            all_denoised.append(denoised_batch.cpu())
            all_clean.append(clean_batch.cpu())
    
    all_denoised = torch.cat(all_denoised, dim=0)
    all_clean = torch.cat(all_clean, dim=0)
    
    final_snr = calculate_snr(all_clean, all_denoised)
    return final_snr

# --- 4. MAIN EXECUTION ---
if __name__ == '__main__':
    
    # --- Hyperparameters ---
    FILE_PATH = "datasets/sst/sst.mnmean.nc"
    
    # --- THIS IS THE NEW, CRITICAL PARAMETER ---
    NUM_NODES_TO_SAMPLE = 200 # You can set this to 100, 200, etc.
    
    K_NEIGHBORS = 5       # 5-NN graph
    D = 6                 # Sample time-series length
    ORIGINAL_SNR_DBS = [12.42, 6.40, 2.87] # Target SNR for SST
    LEARNING_RATE = 1e-3  
    WEIGHT_DECAY = 1e-3   
    NUM_EPOCHS = 200     
    BATCH_SIZE = 16       
    NUM_LAYERS = 3        
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        # --- Step 1: Load and SAMPLE Data ---
        X_clean_full, M, time = load_and_prepare_data(FILE_PATH, num_nodes_to_sample=NUM_NODES_TO_SAMPLE)
        
        # N is now NUM_NODES_TO_SAMPLE (e.g., 200)
        N = X_clean_full.shape[0] 
        T_total = X_clean_full.shape[1]
        
        print(f"Proceeding with N={N} sampled nodes.")
        
        # --- Step 2: Create Adjacency Matrix (now a small 200x200) ---
        W = create_weighted_adjacency_matrix(M, k=K_NEIGHBORS)
        for ORIGINAL_SNR_DB in ORIGINAL_SNR_DBS:
            # --- Step 3: Create Noisy Data ---
            X_noisy_full = add_noise_by_snr(X_clean_full, ORIGINAL_SNR_DB)

            # --- Step 4: Split Data (70/15/15) ---
            train_T = int(T_total * 0.70)
            val_T = int(T_total * 0.15)
            
            X_clean_train, X_noisy_train = X_clean_full[:, :train_T], X_noisy_full[:, :train_T]
            X_clean_val, X_noisy_val = X_clean_full[:, train_T : train_T + val_T], X_noisy_full[:, train_T : train_T + val_T]
            X_clean_test, X_noisy_test = X_clean_full[:, train_T + val_T :], X_noisy_full[:, train_T + val_T :]

            # --- Step 5: Create Sampled DataLoaders ---
            print("Creating data samples...")
            train_dataset = TensorDataset(create_samples(X_noisy_train, D), create_samples(X_clean_train, D))
            val_dataset = TensorDataset(create_samples(X_noisy_val, D), create_samples(X_clean_val, D))
            test_dataset = TensorDataset(create_samples(X_noisy_test, D), create_samples(X_clean_test, D))

            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
            test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

            print(f"Data ready: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test samples.")

            # --- Step 6: Calculate Shift Operators ---
            Z_operators = calculate_shift_operators(W) 

            # --- Step 7: Train and Evaluate for Each Operator ---
            for op_name, z_op in Z_operators.items():
                print(f"\n--- Training for Graph Shift Operator: {op_name} ---")
                
                # --- THIS IS NO LONGER A PROBLEM ---
                # z_op is (200, 200), .toarray() is fast and small.
                z_tensor = torch.from_numpy(z_op.toarray()).to(torch.complex128).to(device)
                
                model = JFRFFNet(N=N, D=D, Z=z_tensor, num_layers=NUM_LAYERS).to(device)
                
                train_model(model, train_loader, val_loader, 
                            NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, device)
                
                print(f"--- Evaluating model for {op_name} on Test Set ---")
                final_snr = evaluate_model(model, test_loader, device)
                print(f"**************************************************")
                print(f"*** Final Test SNR for {op_name}: {final_snr:.2f} dB ***")
                print(f"**************************************************")
            print("-"*50)

    except FileNotFoundError:
        print(f"Error: File not found at {FILE_PATH}")
        print("Please check the file path.")
    except Exception as e:
        print(f"An error occurred: {e}")