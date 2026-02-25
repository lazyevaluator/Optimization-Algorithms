import numpy as np
from scipy.linalg import lu_factor, lu_solve

def mehrotra_pred_corr_lu(A, b, c, max_iter=100, tol=1e-6):
    """ Mehrotra's predictor-corrector method with LU factorization.
        Parameters:
        A: Coefficient matrix (m x n)
        b: Right-hand side vector (m,)
        c: Cost vector (n,)
        max_iter: Maximum number of iterations
        tol: Tolerance for convergence
        Returns:
        A tuple (x, lambda, s, optimal_value) where:
        x: Primal solution vector (n,)
        lambda: Dual solution vector (m,)
        s: Slack variable vector (n,)
        optimal_value: Optimal value of the objective function
    """
    
    m, n = A.shape
    
    x = np.ones(n)
    s = np.ones(n)
    lmbd = np.ones(m)
    eta = 0.995
    
    for k in range(max_iter):
        r_c = A.T @ lmbd + s - c
        r_b = A @ x - b
        r_s = x * s
        
        # Check convergence at the start of the loop
        if np.linalg.norm(r_b) < tol and np.linalg.norm(r_c) < tol and np.linalg.norm(r_s) < tol:
            print(f'Converged in {k} iterations.')
            print(f"Optimal value: {c @ x} achieved at x = {x}, lambda = {lmbd}, s = {s}")
            return (x, lmbd, s, c @ x)
        
        # Assemble the KKT system matrix
        M = np.block([[np.zeros((n,n)), A.T, np.eye(n)],
                      [A, np.zeros((m,m)), np.zeros((m,n))],
                      [np.diag(s), np.zeros((n,m)), np.diag(x)]])
        
        # Factorize the KKT matrix once per iteration
        lu, piv = lu_factor(M)
        
        # Predictor (Affine) Step
        rhs_affine = -np.concatenate([r_c, r_b, r_s])
        delta_affine = lu_solve((lu, piv), rhs_affine)
        
        delta_x_aff = delta_affine[:n]
        delta_lmbd_aff = delta_affine[n:n+m]
        delta_s_aff = delta_affine[n+m:]
        
        # Safe step length calculation (handling empty arrays)
        alpha_aff_pri = min(1.0, np.min(-x[delta_x_aff < 0] / delta_x_aff[delta_x_aff < 0])) if np.any(delta_x_aff < 0) else 1.0
        alpha_aff_dual = min(1.0, np.min(-s[delta_s_aff < 0] / delta_s_aff[delta_s_aff < 0])) if np.any(delta_s_aff < 0) else 1.0
        
        mu = (x @ s) / n
        mu_aff = ((x + alpha_aff_pri * delta_x_aff) @ (s + alpha_aff_dual * delta_s_aff)) / n
        
        sigma = (mu_aff / mu) ** 3
        
        # Corrector Step with updated right-hand side
        rhs = -np.concatenate([r_c, r_b, r_s - sigma * mu * np.ones(n) + delta_x_aff * delta_s_aff])
        delta = lu_solve((lu, piv), rhs)
        
        delta_x = delta[:n]
        delta_lmbd = delta[n:n+m]
        delta_s = delta[n+m:]
        
        # step length calculation
        alpha_pri = min(1.0, eta * np.min(-x[delta_x < 0] / delta_x[delta_x < 0])) if np.any(delta_x < 0) else 1.0
        alpha_dual = min(1.0, eta * np.min(-s[delta_s < 0] / delta_s[delta_s < 0])) if np.any(delta_s < 0) else 1.0
        
        x += alpha_pri * delta_x
        lmbd += alpha_dual * delta_lmbd
        s += alpha_dual * delta_s
        
    print("Reached maximum iterations without convergence.")
    return (x, lmbd, s, c @ x)