import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Añadir src al path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))

from potentials import V_prime_double_well, V_double_prime_double_well

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'stix',
    'font.size': 11
})

# Puntos criticos (consistentes con script 01)
phi_saddle = 0.209  # Del analisis anterior

# 1. ANALISIS DE EIGENVALORES
def get_eigenvalues(gamma, phi_pos):
    k = V_double_prime_double_well(phi_pos)
    delta = gamma**2 - 4*k
    
    if delta >= 0:
        l1 = (-gamma + np.sqrt(delta))/2
        l2 = (-gamma - np.sqrt(delta))/2
    else:
        l1 = complex(-gamma/2, np.sqrt(-delta)/2)
        l2 = complex(-gamma/2, -np.sqrt(-delta)/2)
    return l1, l2

print("=== ANALISIS DE EIGENVALORES ===")
gammas_test = [0.0, 0.1, 0.16, 0.5, 1.0, 2.0]
for g in gammas_test:
    l1, l2 = get_eigenvalues(g, phi_saddle)
    if np.iscomplex(l1):
        kind = "Complex (Spiral)"
    elif l1*l2 < 0:
        kind = "Saddle (Hyperbolic)"
    else:
        kind = "Node"
    
    val_str = f"{l1.real:.3f}, {l2.real:.3f}"
    if np.iscomplex(l1):
        val_str += f" +/- {l1.imag:.3f}i"
    print(f"gamma={g:.2f}: [{val_str}] -> {kind}")

# 2. RETRATOS DE FASE
def plot_phase_portrait(gamma, ax, title):
    u = np.linspace(-1.5, 1.5, 20)
    v = np.linspace(-1.5, 1.5, 20)
    U, V_grid = np.meshgrid(u, v)
    
    dU = V_grid
    dV = -gamma*V_grid - V_prime_double_well(U)
    
    # Normalizar
    N = np.sqrt(dU**2 + dV**2)
    dU, dV = dU/N, dV/N
    
    # Streamplot denso
    u_dense = np.linspace(-1.8, 1.5, 100)
    v_dense = np.linspace(-2.0, 2.0, 100)
    Ud, Vd = np.meshgrid(u_dense, v_dense)
    dUd = Vd
    dVd = -gamma*Vd - V_prime_double_well(Ud)
    
    ax.streamplot(u_dense, v_dense, dUd, dVd, 
                  color=np.sqrt(dUd**2 + dVd**2),
                  cmap='viridis', density=1.2, linewidth=0.8)
    
    # Puntos criticos
    ax.plot(-1.108, 0, 'bo', markersize=8)  # Vacio falso
    ax.plot(phi_saddle, 0, 'rx', markersize=10, markeredgewidth=2)
    ax.plot(0.899, 0, 'go', markersize=8)   # Vacio verdadero
    
    ax.set_title(title)
    ax.set_xlabel(r'$\phi$')
    ax.set_ylabel(r'$\dot{\phi}$')
    ax.grid(True, alpha=0.3)

# Figura
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
plot_phase_portrait(0.0, axes[0], r'Conservative ($\gamma=0$)')
plot_phase_portrait(0.14, axes[1], r'Weak Dissipation ($\gamma=0.14$)')
plot_phase_portrait(1.0, axes[2], r'Strong Dissipation ($\gamma=1.0$)')

plt.tight_layout()
figures_dir = os.path.join(parent_dir, 'figures')
plt.savefig(os.path.join(figures_dir, 'fig_phase_space_topology.pdf'))
# plt.show()  # Deshabilitado para ejecucion automatica\nplt.close()
print("[OK] Figura 2 guardada: Analisis de eigenvalores y topologia")