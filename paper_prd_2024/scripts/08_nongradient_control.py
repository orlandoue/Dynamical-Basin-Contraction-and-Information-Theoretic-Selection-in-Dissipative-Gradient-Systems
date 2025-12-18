import numpy as np
import sys
import os

# Anadir src al path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))

from potentials import V_prime_double_well
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter

# ==================================================
# Funciones auxiliares
# ==================================================
def fisher_information(H, eps=1e-12):
    """Informacion de Fisher para distribucion 2D"""
    H = H + eps
    H = H / H.sum()
    logH = np.log(H)
    
    dlog_dx = (np.roll(logH, -1, axis=0) - np.roll(logH, 1, axis=0)) / 2.0
    dlog_dy = (np.roll(logH, -1, axis=1) - np.roll(logH, 1, axis=1)) / 2.0
    
    return np.sum((dlog_dx**2 + dlog_dy**2) * H)

def perturb_measure(H, noise=0.05, sigma=1.0):
    """Perturba medida para test variacional"""
    perturbed = gaussian_filter(H, sigma=sigma)
    perturbed += noise * np.random.randn(*H.shape)
    perturbed = np.maximum(perturbed, 0)
    return perturbed / perturbed.sum()

# ==================================================
# 1. Dinamica NO gradiente (rotacional)
# ==================================================

def flow_nongradient(state, gamma=0.2, omega=0.8, Vp=V_prime_double_well):
    """
    state = (phi, v)
    Non-gradient dissipative flow:
        dot(phi) = v
        dot(v)   = -V'(phi) - gamma*v + omega*phi
    """
    phi, v = state
    dphi = v
    dv   = -Vp(phi) - gamma*v + omega*phi
    return np.array([dphi, dv])

# ==================================================
# 2. Invariant measure para no-gradiente
# ==================================================

def invariant_measure_nongradient(gamma, omega=0.8, n_traj=30, T_total=200.0,
                                 burnin=50.0, domain=(-2, 2), bins=100):
    """
    Monte Carlo estimate of invariant measure for non-gradient system.
    """
    phi_min, phi_max = domain
    v_min, v_max = domain
    
    hist = np.zeros((bins, bins))
    phi_edges = np.linspace(phi_min, phi_max, bins + 1)
    v_edges = np.linspace(v_min, v_max, bins + 1)
    
    for _ in range(n_traj):
        phi0 = np.random.uniform(phi_min, phi_max)
        v0 = np.random.uniform(v_min, v_max)
        
        t_eval = np.linspace(burnin, T_total, 500)
        
        def rhs(t, y):
            return flow_nongradient(y, gamma, omega, V_prime_double_well)
        
        sol = solve_ivp(
            rhs,
            [0, T_total],
            [phi0, v0],
            t_eval=t_eval,
            method='Radau',
            rtol=1e-8,
            atol=1e-10
        )
        
        for phi, v in zip(sol.y[0], sol.y[1]):
            i = np.digitize(phi, phi_edges) - 1
            j = np.digitize(v, v_edges) - 1
            if 0 <= i < bins and 0 <= j < bins:
                hist[i, j] += 1
    
    return hist / hist.sum()

# ==================================================
# 3. Medida invariante para sistema gradiente (control)
# ==================================================

def invariant_measure_gradient(gamma, n_traj=30, T_total=200.0,
                              burnin=50.0, domain=(-2, 2), bins=100):
    """Medida invariante para sistema gradiente"""
    phi_min, phi_max = domain
    v_min, v_max = domain
    
    hist = np.zeros((bins, bins))
    phi_edges = np.linspace(phi_min, phi_max, bins + 1)
    v_edges = np.linspace(v_min, v_max, bins + 1)
    
    for _ in range(n_traj):
        phi0 = np.random.uniform(phi_min, phi_max)
        v0 = np.random.uniform(v_min, v_max)
        
        t_eval = np.linspace(burnin, T_total, 500)
        sol = solve_ivp(
            lambda t, y: [y[1], -gamma*y[1] - V_prime_double_well(y[0])],
            [0, T_total],
            [phi0, v0],
            t_eval=t_eval,
            method='Radau',
            rtol=1e-8,
            atol=1e-10
        )
        
        for phi, v in zip(sol.y[0], sol.y[1]):
            i = np.digitize(phi, phi_edges) - 1
            j = np.digitize(v, v_edges) - 1
            if 0 <= i < bins and 0 <= j < bins:
                hist[i, j] += 1
    
    return hist / hist.sum()

# ==================================================
# 4. Variational test
# ==================================================

def variational_test(H, n_trials=30):
    """Test de extremalidad de Fisher"""
    F_real = fisher_information(H)
    F_pert = []
    
    for _ in range(n_trials):
        Hp = perturb_measure(H, noise=0.05, sigma=1.0)
        F_pert.append(fisher_information(Hp))
    
    return F_real, np.array(F_pert)

# ==================================================
# 5. Main test
# ==================================================

if __name__ == "__main__":
    
    gamma = 0.3
    omega = 0.8
    
    print("\n" + "="*60)
    print("CONTROL NO-GRADIENTE: TEST DE FISHER")
    print("="*60)
    
    # Medida para sistema NO gradiente
    print("\nCalculando medida para sistema NO gradiente...")
    H_nongrad = invariant_measure_nongradient(gamma, omega, n_traj=25)
    
    F_real_nongrad, F_pert_nongrad = variational_test(H_nongrad, n_trials=30)
    
    print(f"\nSistema NO gradiente (gamma={gamma}, omega={omega}):")
    print(f"  F_real = {F_real_nongrad:.6e}")
    print(f"  F_pert (media) = {F_pert_nongrad.mean():.6e}")
    print(f"  F_pert (std)   = {F_pert_nongrad.std():.6e}")
    
    if F_real_nongrad < F_pert_nongrad.mean():
        print("  -> La medida invariante MINIMIZA la informacion de Fisher")
        extremal_nongrad = "MINIMIZA"
    else:
        print("  -> La medida invariante NO minimiza la informacion de Fisher")
        extremal_nongrad = "NO minimiza"
    
    # Medida para sistema gradiente (control)
    print("\nCalculando medida para sistema gradiente (control)...")
    H_grad = invariant_measure_gradient(gamma, n_traj=25)
    
    F_real_grad, F_pert_grad = variational_test(H_grad, n_trials=30)
    
    print(f"\nSistema gradiente (gamma={gamma}):")
    print(f"  F_real = {F_real_grad:.6e}")
    print(f"  F_pert (media) = {F_pert_grad.mean():.6e}")
    print(f"  F_pert (std)   = {F_pert_grad.std():.6e}")
    
    if F_real_grad < F_pert_grad.mean():
        print("  -> La medida invariante MINIMIZA la informacion de Fisher")
        extremal_grad = "MINIMIZA"
    else:
        print("  -> La medida invariante NO minimiza la informacion de Fisher")
        extremal_grad = "NO minimiza"
    
    print("\n" + "="*60)
    print("CONCLUSION:")
    print(f"  • Sistema gradiente: {extremal_grad} Fisher")
    print(f"  • Sistema NO gradiente: {extremal_nongrad} Fisher")
    print(f"  • Ratio F_nongrad/F_grad = {F_real_nongrad/F_real_grad:.3f}")
    print("="*60)