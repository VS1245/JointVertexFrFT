import json
import pandas as pd
import numpy as np
import glob
from scipy.sparse import lil_matrix, csc_matrix
from math import radians, cos, sin, asin, sqrt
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
    if noise_power == 0: return float('inf')
    return 10 * np.log10(signal_power / noise_power)

def create_samples(data, D):
    N, T_total = data.shape
    M = T_total - D + 1 
    samples = np.zeros((M, N, D))
    for i in range(M):
        samples[i] = data[:, i:i+D]
    
    # --- FIX 1: CHANGE TO FLOAT64 (Double) ---
    return torch.tensor(samples, dtype=torch.float64) 

# --- 2. MULTI-FILE DATA LOADING ---
def load_and_prepare_brest_data_multi(file_pattern, json_path):
    print(f"Loading Metadata: {json_path}...")
    with open(json_path, 'r') as f:
        geo_data = json.load(f)

    # 1. Extract Coordinates {StationID: [Lat, Lon]}
    coords_map = {}
    for feature in geo_data['features']:
        sid = str(feature['properties']['Identifiant']).strip()
        lon, lat = feature['geometry']['coordinates']
        coords_map[sid] = [lat, lon]

    print(f"Loading Signal Data from pattern: {file_pattern}...")
    file_list = glob.glob(file_pattern)
    if not file_list:
        raise FileNotFoundError(f"No files found matching: {file_pattern}")
    
    df_list = []
    for file in file_list:
        try:
            temp_df = pd.read_csv(file, na_values=['mq'], low_memory=False)
            temp_df.columns = temp_df.columns.str.strip()
            
            required_cols = {'numer_sta', 'date', 't'}
            if required_cols.issubset(temp_df.columns):
                temp_df['numer_sta'] = temp_df['numer_sta'].astype(str).str.strip()
                df_list.append(temp_df[['numer_sta', 'date', 't']])
        except Exception as e:
            print(f"Skipping file {file}: {e}")
    
    if not df_list: raise ValueError("No valid data loaded from files.")

    full_df = pd.concat(df_list, ignore_index=True)
    full_df = full_df[full_df['numer_sta'] != 'EOF']
    full_df['t'] = pd.to_numeric(full_df['t'], errors='coerce')
    
    # Handle duplicates
    full_df = full_df.groupby(['date', 'numer_sta'], as_index=False)['t'].mean()

    # Pivot
    X_df = full_df.pivot(index='date', columns='numer_sta', values='t')
    
    # --- FIX: DROP EMPTY STATIONS ---
    # This removes columns that contain ONLY NaNs
    original_count = len(X_df.columns)
    X_df = X_df.dropna(axis=1, how='all')
    print(f"Dropped {original_count - len(X_df.columns)} empty stations.")

    # 2. Align Data
    csv_ids = set(X_df.columns)
    json_ids = set(coords_map.keys())
    common_ids = sorted(list(csv_ids & json_ids))
    
    print(f"Intersection (Valid Stations): {len(common_ids)}")

    if len(common_ids) == 0: 
        raise ValueError("No intersection between station IDs.")

    X_df = X_df[common_ids]
    M = np.array([coords_map[sid] for sid in common_ids])
    X = X_df.values.T 
    
    # 3. Final Interpolation (for partial missing data)
    if np.isnan(X).any():
        print("Interpolating remaining missing values...")
        X_df_filled = X_df.interpolate(method='linear', limit_direction='both').fillna(method='bfill').fillna(method='ffill')
        X = X_df_filled.values.T

    # 4. Final Safety Check
    if np.isnan(X).any():
        # If it still fails, fill remaining with global mean (last resort)
        print("Warning: NaNs remain after interpolation. Filling with global mean.")
        global_mean = np.nanmean(X)
        X = np.nan_to_num(X, nan=global_mean)

    X = X - 273.15 # Kelvin to Celsius
    time_stamps = X_df.index.values
    return X, M, time_stamps

# --- 3. CUSTOM HAVERSINE ADJACENCY MATRIX ---

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371 
    return c * r

def create_geographical_adjacency_matrix(M, k=5):
    N = M.shape[0]
    print(f"Calculating Haversine distances for {N} nodes...")
    
    dist_matrix = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                dist_matrix[i, j] = haversine(M[i][0], M[i][1], M[j][0], M[j][1])
            else:
                dist_matrix[i, j] = 0.0

    sigma = np.std(dist_matrix)
    if sigma == 0: sigma = 1.0 # Safety check
    sigma_squared = sigma**2
    print(f"Calculated sigma (km): {sigma:.4f}")

    W = lil_matrix((N, N))
    k = min(k, N - 1)
    if k < 1: k = 1

    print(f"Building {k}-NN graph...")
    for i in range(N):
        sorted_indices = np.argsort(dist_matrix[i])
        neighbors = sorted_indices[1:k+1]
        for j in neighbors:
            dist_sq = dist_matrix[i, j]**2
            weight = np.exp(-dist_sq / sigma_squared)
            W[i, j] = weight
            W[j, i] = weight 
            
    return W.tocsc()

# --- 4. TRAINING WRAPPER ---

def train_model(model, train_loader, val_loader, num_epochs, learning_rate, weight_decay, device):
    criterion = nn.MSELoss() 
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay) 
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for noisy_batch, clean_batch in train_loader:
            # Ensure tensors are on device
            noisy_batch = noisy_batch.to(device)
            clean_batch = clean_batch.to(device)
            
            optimizer.zero_grad()
            denoised_batch = model(noisy_batch)
            loss = criterion(denoised_batch, clean_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            avg_loss = train_loss / len(train_loader)
            print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_loss:.4f}")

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
    
    if not all_denoised: return 0.0
    return calculate_snr(torch.cat(all_clean, dim=0), torch.cat(all_denoised, dim=0))

# --- 5. MAIN EXECUTION ---
if __name__ == '__main__':
    
    DATA_PATTERN = "datasets/brest/*.txt" 
    JSON_PATH = "datasets/brest/coords_radomeh.json"
    
    # number of negighbours for adjacency matrix
    K_NEIGHBORS = 5   
    #  size of temporal window
    D = 6                 
    ORIGINAL_SNR_DBs = [11.67, 10.08,8.74]
    LEARNING_RATE = 1e-3  
    # weight decay for optimizer
    WEIGHT_DECAY = 1e-3   
    NUM_EPOCHS = 200
    BATCH_SIZE = 8       
    NUM_LAYERS = 3        
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        # 1. Load Data
        X_clean_full, M, time = load_and_prepare_brest_data_multi(DATA_PATTERN, JSON_PATH)
        N = X_clean_full.shape[0] 
        T_total = X_clean_full.shape[1]
        
        # 2. Build Graph 
        W = create_geographical_adjacency_matrix(M, k=K_NEIGHBORS)
        for ORIGINAL_SNR_DB in ORIGINAL_SNR_DBs:
            print(f"\n=== Processing for Original SNR: {ORIGINAL_SNR_DB} dB ===")
            # 3. Add Noise
            X_noisy_full = add_noise_by_snr(X_clean_full, ORIGINAL_SNR_DB)
            
            train_T = int(T_total * 0.70)
            val_T = int(T_total * 0.15)
            
            X_clean_train, X_noisy_train = X_clean_full[:, :train_T], X_noisy_full[:, :train_T]
            X_clean_val, X_noisy_val = X_clean_full[:, train_T : train_T + val_T], X_noisy_full[:, train_T : train_T + val_T]
            X_clean_test, X_noisy_test = X_clean_full[:, train_T + val_T :], X_noisy_full[:, train_T + val_T :]

            # 4. Data Loaders
            train_dataset = TensorDataset(create_samples(X_noisy_train, D), create_samples(X_clean_train, D))
            val_dataset = TensorDataset(create_samples(X_noisy_val, D), create_samples(X_clean_val, D))
            test_dataset = TensorDataset(create_samples(X_noisy_test, D), create_samples(X_clean_test, D))

            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
            test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

            # 5. Train
            Z_operators = calculate_shift_operators(W) 

            for op_name, z_op in Z_operators.items():
                print(f"\n--- Training with Operator: {op_name} ---")
                z_tensor = torch.from_numpy(z_op.toarray()).to(torch.complex128).to(device)
                
                # --- FIX 2: FORCE MODEL TO DOUBLE PRECISION ---
                model = JFRFFNet(N=N, D=D, Z=z_tensor, num_layers=NUM_LAYERS).double().to(device)
                
                train_model(model, train_loader, val_loader, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, device)
                final_snr = evaluate_model(model, test_loader, device)
                print(f"*** Final Test SNR ({op_name}): {final_snr:.2f} dB ***")
                print("-" * 50)

    except FileNotFoundError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")