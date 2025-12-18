import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# AÃ+/-adir src al path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))

from potentials import V_prime_double_well
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter

# -----------------------------
# Funciones auxiliares
# -----------------------------
def invariant_measure(gamma, V_prime_func, n_traj=30, T_total=200.0, 
                      burnin=50.0, domain=(-2, 2), bins=100):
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

def fisher_information(H, eps=1e-12):
    """InformaciÃ³n de Fisher para distribuciÃ³n 2D"""
    H = H + eps
    H = H / H.sum()
    logH = np.log(H)
    
    # Derivadas centradas
    dlog_dx = (np.roll(logH, -1, axis=0) - np.roll(logH, 1, axis=0)) / 2.0
    dlog_dy = (np.roll(logH, -1, axis=1) - np.roll(logH, 1, axis=1)) / 2.0
    
    return np.sum((dlog_dx**2 + dlog_dy**2) * H)

def perturb_measure(H, noise=0.05, sigma=1.0):
    """Perturba medida para test variacional"""
    perturbed = gaussian_filter(H, sigma=sigma)
    perturbed += noise * np.random.randn(*H.shape)
    perturbed = np.maximum(perturbed, 0)
    return perturbed / perturbed.sum()

# -----------------------------
# Parameters
# -----------------------------
gamma = 0.3
n_trials = 50

# -----------------------------
# Compute invariant measure
# -----------------------------
print("Calculando medida invariante...")
H = invariant_measure(gamma, V_prime_double_well, n_traj=40, bins=100)

# -----------------------------
# Fisher information test
# -----------------------------
print("Realizando test de extremalidad...")
F_real = fisher_information(H)

F_pert = []
for i in range(n_trials):
    if i % 10 == 0:
        print(f"  PerturbaciÃ³n {i+1}/{n_trials}")
    H_pert = perturb_measure(H, noise=0.05, sigma=1.0)
    F_pert.append(fisher_information(H_pert))

F_pert = np.array(F_pert)

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(6.5, 4.5))

labels = ["Invariant measure", "Perturbed measures"]
values = [F_real, F_pert.mean()]
errors = [0.0, F_pert.std()]

bars = plt.bar(labels, values, yerr=errors, capsize=6, 
               color=['skyblue', 'lightcoral'], edgecolor='black')

plt.ylabel("Fisher information")
plt.title("Invariant Measure Extremizes Fisher Information")

plt.yscale("log")
plt.grid(True, which="both", linestyle="--", alpha=0.4)

# AÃ+/-adir valores numÃ©ricos
for bar, value in zip(bars, values):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height*1.05,
             f'{value:.1e}', ha='center', va='bottom', fontsize=9)

# Guardar figura
figures_dir = os.path.join(parent_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "fig_fisher_extremality.pdf"))
# plt.show()  # Deshabilitado para ejecucion automatica\nplt.close()

print(f"\nâœ“ Figura guardada en: {os.path.join(figures_dir, 'fig_fisher_extremality.pdf')}")
print(f"  Fisher (medida invariante): {F_real:.2e}")
print(f"  Fisher (perturbaciones): {F_pert.mean():.2e} Â+/- {F_pert.std():.2e}")
print(f"  Ratio: {F_real/F_pert.mean():.2f}")
