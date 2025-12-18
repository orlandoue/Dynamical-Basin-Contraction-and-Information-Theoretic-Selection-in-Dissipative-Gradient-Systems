import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# AÃ+/-adir src al path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))

from potentials import POTENTIALS
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter

# -----------------------------
# Funciones auxiliares (mismas que en script 05)
# -----------------------------
def invariant_measure(gamma, V_prime_func, n_traj=20, T_total=200.0, 
                      burnin=50.0, domain=(-2, 2), bins=80):
    """Calcula medida invariante por muestreo de trayectorias"""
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
            lambda t, y: [y[1], -gamma*y[1] - V_prime_func(y[0])],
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

def effective_support(H, eps=1e-5):
    """FracciÃ³n del espacio con medida > eps"""
    return np.sum(H > eps) / H.size

# -----------------------------
# Parameters
# -----------------------------
gammas = np.array([0.0, 0.1, 0.3, 0.5])
eps = 1e-5

supports = {}

# -----------------------------
# Compute support for each potential
# -----------------------------
print("Calculando universalidad...")
for name, Vp in POTENTIALS.items():
    print(f"  Potencial: {name}")
    supp = []
    for gamma in gammas:
        H = invariant_measure(gamma, Vp, n_traj=15, bins=80)
        s = effective_support(H, eps=eps)
        supp.append(s)
    supports[name] = np.array(supp)

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(6.5, 4.5))

colors = ['darkblue', 'darkgreen', 'darkred']
for (name, supp), color in zip(supports.items(), colors):
    plt.plot(gammas, supp, marker='o', linewidth=2, label=name, color=color)

plt.xlabel(r"Dissipation parameter $\gamma$")
plt.ylabel(r"Effective support fraction $S(\gamma)$")
plt.title("Universality of Phase-Space Support Collapse")

plt.yscale("log")
plt.grid(True, which="both", linestyle="--", alpha=0.4)
plt.legend(frameon=False)

# Guardar figura
figures_dir = os.path.join(parent_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "fig_universality.pdf"))
# plt.show()  # Deshabilitado para ejecucion automatica\nplt.close()

print(f"\nâœ“ Figura guardada en: {os.path.join(figures_dir, 'fig_universality.pdf')}")
for name, supp in supports.items():
    print(f"  {name}: {supp[0]:.3e} â†’ {supp[-1]:.3e} (reducciÃ³n {supp[0]/supp[-1]:.1f}x)")
