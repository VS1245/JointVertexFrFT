import numpy as np
from scipy.sparse import csc_matrix, diags, identity

def calculate_shift_operators(A):
    """
    Calculates various graph shift operators based on a given
    adjacency matrix A (or W).

    Args:
        A (csc_matrix): A sparse N-by-N adjacency matrix.

    Returns:
        dict: A dictionary containing all the calculated operators.
    """
    N = A.shape[0]
    
    # --- 1. Degree Matrix D ---
    # Calculate the degree of each node (sum of weights for each row)
    # .A converts the sparse matrix sum to a dense 1D numpy array
    degree = A.sum(axis=1).A.flatten()
    
    # Create a sparse diagonal matrix D
    D = diags(degree, 0, format='csc')
    
    # --- 2. Laplacian Matrix L ---
    # L = D - A
    L = D - A
    
    # --- 3. Row-normalized adjacency Q = D^-1 * A ---
    # We need D^-1 (inverse of D).
    # Handle nodes with degree 0 to avoid division by zero.
    with np.errstate(divide='ignore'):
        inv_degree = 1.0 / degree
        inv_degree[np.isinf(inv_degree)] = 0  # Set infs from 1/0 to 0
        
    # Create a sparse diagonal matrix D_inv
    D_inv = diags(inv_degree, 0, format='csc')
    
    # Q = D^-1 * A (sparse matrix multiplication)
    Q = D_inv @ A
    
    # --- 4. Symmetric normalized adjacency A_sym = D^-1/2 * A * D^-1/2 ---
    # We need D^-1/2 (inverse square root of D).
    with np.errstate(divide='ignore'):
        inv_sqrt_degree = 1.0 / np.sqrt(degree)
        inv_sqrt_degree[np.isinf(inv_sqrt_degree)] = 0
    
    # Create a sparse diagonal matrix D_inv_sqrt
    D_inv_sqrt = diags(inv_sqrt_degree, 0, format='csc')
    
    # A_sym = D^-1/2 * A * D^-1/2
    A_sym = D_inv_sqrt @ A @ D_inv_sqrt
    
    # --- 5. Normalized Laplacian L_norm = I - A_sym ---
    # Create a sparse identity matrix I
    I = identity(N, format='csc')
    
    # L_norm = I - A_sym
    L_norm = I - A_sym
    
    # Store all operators in a dictionary
    operators = {
        'A': A,
        'D': D,
        'L': L,
        'Q_row_norm': Q,
        'A_sym_norm': A_sym,
        'L_norm': L_norm
    }
    
    return operators

# --- Example Usage ---
# Assuming you have your sparse adjacency matrix 'W'
# (from the 'create_weighted_adjacency_matrix' function)

# For this example, let's create a small 4-node 'W'
# W_dense = np.array([
#     [0, 2, 0, 1],
#     [2, 0, 1, 0],
#     [0, 1, 0, 3],
#     [1, 0, 3, 0]
# ])
# W_sparse = csc_matrix(W_dense)

# print("--- Input Adjacency Matrix A (W) ---")
# print(W_sparse.toarray())

# --- This is the function you asked for ---
# graph_operators = calculate_shift_operators(W_sparse)

# --- Print the results ---
# for name, operator in graph_operators.items():
#     print(f"\n--- {name} ---")
#     print(operator.toarray())