import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# AÃ+/-adir src al path (Windows especÃ­fico)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))

from potentials import V_double_well, V_prime_double_well
from scipy.optimize import fsolve

# Configurar estilo
plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'stix',
    'font.size': 12
})

# Encontrar puntos crÃ­ticos
phi_guesses = [-1.5, 0.2, 1.2]
roots = []
for guess in phi_guesses:
    root = fsolve(V_prime_double_well, guess)[0]
    if not any(np.isclose(root, r, atol=1e-6) for r in roots):
        roots.append(root)
roots.sort()

phi_left, phi_saddle, phi_right = roots

# Graficar
phi = np.linspace(-1.6, 1.6, 400)
V_vals = V_double_well(phi)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(phi, V_vals, 'k-', linewidth=1.5, label=r'$V(\phi)$')

# CORRECCIÃ“N: etiquetas fÃ­sicas correctas
ax.plot(phi_left, V_double_well(phi_left), 'bo', 
        label='False vacuum (metastable)')
ax.plot(phi_saddle, V_double_well(phi_saddle), 'rx', 
        markersize=8, markeredgewidth=2, label='Saddle point')
ax.plot(phi_right, V_double_well(phi_right), 'go', 
        label='True vacuum (global)')

# Anotaciones
ax.text(phi_left, V_double_well(phi_left)-0.5, r'$\phi_-$', 
        ha='center', color='blue', fontsize=14)
ax.text(phi_saddle, V_double_well(phi_saddle)+0.3, r'$\phi_s$', 
        ha='center', color='red', fontsize=14)
ax.text(phi_right, V_double_well(phi_right)-0.5, r'$\phi_+$', 
        ha='center', color='green', fontsize=14)

ax.set_xlabel(r'Field $\phi$')
ax.set_ylabel(r'Potential $V(\phi)$')
ax.set_title('Asymmetric Double-Well Potential')
ax.grid(True, alpha=0.3, ls=':')
ax.legend(loc='upper center', frameon=False)
ax.set_ylim(-2.5, 2.0)

# Guardar (Windows usa backslash)
figures_dir = os.path.join(parent_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'fig_potential_profile.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(figures_dir, 'fig_potential_profile.png'), dpi=300)
# plt.show()  # Deshabilitado para ejecucion automatica\nplt.close()

print(f"âœ“ Figura 1 guardada en: {figures_dir}")
print(f"  phi_left={phi_left:.3f}, phi_saddle={phi_saddle:.3f}, phi_right={phi_right:.3f}")
