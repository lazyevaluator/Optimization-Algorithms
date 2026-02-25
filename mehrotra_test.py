import numpy as np
from scipy.optimize import linprog
from mehrotra_pred_corr import mehrotra_pred_corr_lu

def generate_feasible_lp(m, n, seed=42):
    """Generates a random, strictly feasible, and bounded LP."""
    np.random.seed(seed)
    
    # Random constraint matrix
    A = np.random.randn(m, n)
    
    # Generate a strictly feasible interior primal point to define b
    x_interior = np.random.rand(n) + 0.5 
    b = A @ x_interior
    
    # Generate a strictly feasible interior dual point to define c
    lmbd_interior = np.random.randn(m)
    s_interior = np.random.rand(n) + 0.5
    c = A.T @ lmbd_interior + s_interior
    
    return A, b, c

def test_mehrotra_lu():
    m, n = 15, 30
    print(f"Generating random LP with {m} constraints and {n} variables...")
    A, b, c = generate_feasible_lp(m, n)
    
    print("\n--- Running scipy.optimize.linprog ---")
    scipy_res = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method='highs')
    print(f"Scipy Status: {scipy_res.message}")
    print(f"Scipy Optimal Value: {scipy_res.fun:.6f}")
    
    print("\n--- Running Custom Mehrotra LU ---")
    # Assuming mehrotra_pred_corr_lu is defined in your namespace
    x_custom, lmbd_custom, s_custom, obj_custom = mehrotra_pred_corr_lu(A, b, c)
    
    print("\n--- Comparison ---")
    difference = abs(scipy_res.fun - obj_custom)
    print(f"Absolute Difference in Objective: {difference:.2e}")
    
    if np.isclose(scipy_res.fun, obj_custom, atol=1e-4):
        print("✅ Test Passed: Objective values match.")
    else:
        print("❌ Test Failed: Objective values differ significantly.")

# Run the test
if __name__ == "__main__":
    test_mehrotra_lu()