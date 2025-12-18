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

# Configuration
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'stix', 'font.size': 12})

# Potential parameters
u_saddle = 0.209

# Simulation config
T_MAX = 20.0
u_range = np.linspace(-1.5, 0.5, 60)
v_range = np.linspace(-1.0, 4.0, 60)

def check_escape(args):
    u0, v0, gamma = args
    
    def rhs(t, y):
        u, v = y
        return [v, -gamma*v - V_prime_double_well(u)]
    
    def escape_event(t, y):
        return y[0] - (u_saddle + 0.02)
    escape_event.terminal = True
    escape_event.direction = 1.0
    
    sol = solve_ivp(rhs, [0, T_MAX], [u0, v0], 
                    events=escape_event, rtol=1e-5, atol=1e-5)
    
    return 1 if len(sol.t_events[0]) > 0 else 0

def generate_basin_map_serial(gamma, ax):
    """Serial version for Windows compatibility"""
    Z = np.zeros((len(v_range), len(u_range)))
    
    print(f"  Calculating gamma={gamma}...")
    for i, v in enumerate(v_range):
        for j, u in enumerate(u_range):
            Z[i, j] = check_escape((u, v, gamma))
    
    # Plot: Blue (0) = Trapped, Red (1) = Escape
    ax.contourf(u_range, v_range, Z, levels=[-0.1, 0.5, 1.1], 
                colors=['#1f77b4', '#d62728'], alpha=0.7)

    ax.set_title(fr'$\gamma = {gamma}$')
    ax.set_xlabel(r'Initial Position $\phi_0$')
    ax.set_ylabel(r'Initial Velocity $\dot{\phi}_0$')
    ax.grid(True, alpha=0.3, ls=':')

    escape_fraction = np.sum(Z) / Z.size
    return escape_fraction

if __name__ == '__main__':
    print("GENERATING BASIN MAPS...")
    print("Using SERIAL version (stable on Windows)")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    
    # 1. Conservative
    frac1 = generate_basin_map_serial(0.0, axes[0])
    # 2. Critical
    frac2 = generate_basin_map_serial(0.16, axes[1])
    # 3. Saturation
    frac3 = generate_basin_map_serial(0.50, axes[2])
    
    # Add text
    axes[0].text(0.05, 0.9, f'Escape: {frac1:.1%}', 
                 transform=axes[0].transAxes, color='white', fontweight='bold')
    axes[1].text(0.05, 0.9, f'Escape: {frac2:.1%}', 
                 transform=axes[1].transAxes, color='white', fontweight='bold')
    axes[2].text(0.05, 0.9, f'Escape: {frac3:.1%}', 
                 transform=axes[2].transAxes, color='white', fontweight='bold')
    
    plt.suptitle('Global Basin Collapse: The Fundamental Nature of the Wall', 
                 fontsize=14, y=1.05)
    plt.tight_layout()
    
    # Save figure
    figures_dir = os.path.join(parent_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    plt.savefig(os.path.join(figures_dir, 'fig_basin_collapse.pdf'))
    
    print("-" * 50)
    print("[OK] ANALYSIS COMPLETE.")
    print(f"  Gamma=0.00 -> Escape area: {frac1:.1%}")
    print(f"  Gamma=0.16 -> Escape area: {frac2:.1%}")
    print(f"  Gamma=0.50 -> Escape area: {frac3:.1%}")
    if frac3 > 0:
        print(f"  Total reduction: {frac1/frac3:.1f}x")
    else:
        print("  Total reduction: Infinite")
    print("-" * 50)
    # plt.show()
    plt.close()
