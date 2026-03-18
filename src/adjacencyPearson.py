import numpy as np
import pandas as pd
from datasets import load_dataset

# ---------------------------------------------------------
# 1. Load METR-LA (HuggingFace version)
# ---------------------------------------------------------
def compute_pearson_adjacency(ds):

    # # METR-LA HF dataset contains:
    # #   ds["train"]["values"][t] => array of speed values for sensors at time t
    # # Shape: (T, N) = (#timestamps, #sensors)

    # X = np.array(ds["train"]["values"])     # shape (T, 207)
    # print("Data shape:", X.shape)

    # # ---------------------------------------------------------
    # # 2. Preprocess (fill NaNs, normalize)
    # # ---------------------------------------------------------
    # df = pd.DataFrame(X)
    # df = df.interpolate(limit_direction='both', axis=0)   # good for METR
    # X = df.values

    # # Standardization (mean 0, std 1)
    # X = (X - X.mean(axis=0)) / X.std(axis=0)
    # X = np.nan_to_num(X)

    # # ---------------------------------------------------------
    # # 3. Compute Pearson Correlation Matrix
    # # ---------------------------------------------------------
    # C = np.corrcoef(X.T)         # shape: (207, 207)
    # C = np.nan_to_num(C)
    # C = np.clip(C, -1, 1)

    # print("Corr matrix shape:", C.shape)

    # # ---------------------------------------------------------
    # # 4. Convert Correlation → Adjacency
    # # ---------------------------------------------------------

    # # --- A) Threshold-based adjacency ----
    # THRESHOLD = 0.3
    # A_threshold = (np.abs(C) >= THRESHOLD).astype(float)
    # np.fill_diagonal(A_threshold, 0)

    # # --- B) Top-K adjacency (recommended for GNNs) ----
    # TOP_K = 8
    # N = C.shape[0]
    # A_topk = np.zeros_like(C)

    # for i in range(N):
    #     # Ignore self
    #     abs_row = np.abs(C[i]).copy()
    #     abs_row[i] = -np.inf
    #     idx = np.argpartition(-abs_row, TOP_K)[:TOP_K]
    #     A_topk[i, idx] = 1

    # # Symmetrize
    # A_topk = np.maximum(A_topk, A_topk.T)

    # # --- C) Weighted adjacency (abs corr) ----
    # A_weighted = np.abs(C)
    # np.fill_diagonal(A_weighted, 0)

    # return A_topk

    df = ds.to_pandas()

    # 2. Extract unique node list
    nodes = sorted(df["node_id"].unique())
    num_nodes = len(nodes)
    print("Number of sensors:", num_nodes)

    # 3. Extract the main time series value for correlation
    # We choose x_t+0_d0 = speed at current time
    value_col = "x_t+0_d0"

    # Build a dict: node_id → list of values (time series)
    series = {node: df[df["node_id"] == node][value_col].values for node in nodes}

    # Make all series the same length (trim to min length)
    min_len = min(len(v) for v in series.values())
    for k in series:
        series[k] = series[k][:min_len]

    # 4. Stack into matrix X: shape (N, T)
    X = np.stack([series[node] for node in nodes], axis=0)

    print("Time-series matrix shape:", X.shape)  # (num_nodes, T)

    # 5. Compute Pearson correlation adjacency
    corr = np.corrcoef(X)
    corr = np.nan_to_num(corr)
    adj = np.abs(corr)

    # Remove self-loops
    np.fill_diagonal(adj, 0)

    print("Adjacency shape:", adj.shape)
    return adj


if __name__ == "__main__":
    ds = load_dataset("witgaw/METR-LA")
    k = compute_pearson_adjacency(ds['train'])
    print(k.shape)