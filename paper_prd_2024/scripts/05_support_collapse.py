import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))

from potentials import V_prime_double_well
from scipy.integrate import solve_ivp

# -----------------------------
# Auxiliary Functions
# -----------------------------
def invariant_measure(gamma, V_prime_func, n_traj=20, T_total=200.0, 
                      burnin=50.0, domain=(-2, 2), bins=80):
    """
    Calculates invariant measure via trajectory sampling.
    High fidelity mode: T_total=200, strict tolerances.
    """
    phi_min, phi_max = domain
    v_min, v_max = domain
    
    hist = np.zeros((bins, bins))
    phi_edges = np.linspace(phi_min, phi_max, bins + 1)
    v_edges = np.linspace(v_min, v_max, bins + 1)
    
    # Progress indicator inside the function
    for k in range(n_traj):
        # Random initial condition
        phi0 = np.random.uniform(phi_min, phi_max)
        v0 = np.random.uniform(v_min, v_max)
        
        # Integrate trajectory (High Precision)
        t_eval = np.linspace(burnin, T_total, 1000)
        
        try:
            sol = solve_ivp(
                lambda t, y: [y[1], -gamma*y[1] - V_prime_func(y[0])],
                [0, T_total],
                [phi0, v0],
                t_eval=t_eval,
                method='Radau', # Robust method for stiff equations
                rtol=1e-8,      # High precision
                atol=1e-10      # High precision
            )
            
            # Histogram
            for phi, v in zip(sol.y[0], sol.y[1]):
                i = np.digitize(phi, phi_edges) - 1
                j = np.digitize(v, v_edges) - 1
                if 0 <= i < bins and 0 <= j < bins:
                    hist[i, j] += 1
        except Exception:
            # Skip failed integrations without crashing
            continue
    
    # Avoid division by zero if empty
    total_samples = hist.sum()
    if total_samples == 0:
        return hist
        
    return hist / total_samples

def effective_support(H, eps=1e-5):
    """Fraction of phase space with measure > eps"""
    if H.sum() == 0: return 0.0
    return np.sum(H > eps) / H.size

# -----------------------------
# Parameters
# -----------------------------
# We keep the original gamma resolution
gammas = np.linspace(0.0, 0.6, 13) 
eps = 1e-5
support = []

# -----------------------------
# Compute effective support
# -----------------------------
if __name__ == '__main__':
    print("="*60)
    print("[START] CALCULATING SUPPORT CONTRACTION (HIGH PRECISION)")
    print("Note: This script takes time. Please wait...")
    print("="*60)

    for i, gamma in enumerate(gammas):
        print(f"  Processing gamma={gamma:.2f} ({i+1}/{len(gammas)})...")
        # n_traj=20 is a balance. For publication quality use 50+, but 20 works for plotting.
        H = invariant_measure(gamma, V_prime_double_well, n_traj=20, bins=80)
        supp = effective_support(H, eps=eps)
        support.append(supp)

    support = np.array(support)

    # -----------------------------
    # Plot
    # -----------------------------
    plt.figure(figsize=(6.5, 4.5))
    plt.plot(gammas, support, marker='o', linewidth=2, color='darkblue')

    plt.xlabel(r"Dissipation parameter $\gamma$")
    plt.ylabel(r"Effective support fraction $S(\gamma)$")
    plt.title("Collapse of Dynamically Accessible Phase Space")

    plt.yscale("log")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)

    # Save figure
    figures_dir = os.path.join(parent_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "fig_support_collapse.pdf"))

    print(f"\n[OK] Figure saved at: {os.path.join(figures_dir, 'fig_support_collapse.pdf')}")
    if len(support) > 0:
        print(f"  Support at gamma=0: {support[0]:.3e}")
        print(f"  Support at gamma=0.6: {support[-1]:.3e}")
        if support[-1] > 0:
            print(f"  Reduction factor: {support[0]/support[-1]:.1f}x")

    plt.close()
