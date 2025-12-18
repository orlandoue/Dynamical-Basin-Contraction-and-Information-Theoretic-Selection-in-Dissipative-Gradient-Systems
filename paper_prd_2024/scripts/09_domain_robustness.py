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

# ==============================
# GENERAL CONFIG
# ==============================
plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'stix',
    'font.size': 11,
    'figure.dpi': 150
})

T_MAX = 20.0
u_saddle = 0.209

# ==============================
# DYNAMICS
# ==============================
def check_escape(args):
    u0, v0, gamma = args
    
    def rhs(t, y):
        u, v = y
        return [v, -gamma*v - V_prime_double_well(u)]
    
    def escape_event(t, y):
        return y[0] - (u_saddle + 0.02)
    escape_event.terminal = True
    escape_event.direction = 1.0
    
    sol = solve_ivp(
        rhs, [0, T_MAX], [u0, v0],
        events=escape_event,
        rtol=1e-5, atol=1e-5
    )
    
    return 1 if len(sol.t_events[0]) > 0 else 0

def run_domain_serial(domain_name, bounds, gammas, resolution):
    """Serial version for Windows"""
    print(f"  Domain: {domain_name}")
    
    u_vals = np.linspace(*bounds["u"], resolution)
    v_vals = np.linspace(*bounds["v"], resolution)
    
    escape_fractions = []
    
    for gamma in gammas:
        print(f"    gamma={gamma:.2f}...")
        total = 0
        count = 0
        
        for v in v_vals:
            for u in u_vals:
                total += check_escape((u, v, gamma))
                count += 1
        
        escape_fraction = total / count if count > 0 else 0
        escape_fractions.append(escape_fraction)
        print(f"      Escape: {escape_fraction:.1%}")
    
    return escape_fractions

# Main execution block
if __name__ == '__main__':
    # ==============================
    # TEST DOMAINS
    # ==============================
    domains = {
        "Compact": {
            "u": (-1.0, 0.3),
            "v": (-0.5, 2.5)
        },
        "Extended": {
            "u": (-1.5, 0.5),
            "v": (-1.0, 4.0)
        },
        "HighVelocity": {
            "u": (-1.2, 0.2),
            "v": (1.0, 6.0)
        }
    }
    
    gammas = [0.0, 0.16, 0.5]
    resolution = 40  # Kept reduced for testing as requested
    
    results = {}
    
    # ==============================
    # EXECUTION
    # ==============================
    print("="*60)
    print("[START] DOMAIN ROBUSTNESS TEST (SERIAL)")
    print("="*60)
    
    for domain_name, bounds in domains.items():
        fractions = run_domain_serial(domain_name, bounds, gammas, resolution)
        results[domain_name] = fractions
    
    # ==============================
    # FINAL VISUALIZATION
    # ==============================
    fig, ax = plt.subplots(figsize=(7, 5))
    
    colors = {'Compact': 'blue', 'Extended': 'green', 'HighVelocity': 'red'}
    for domain_name, fractions in results.items():
        ax.plot(gammas, fractions, marker='o', label=domain_name,
                linewidth=2, markersize=8, color=colors[domain_name])
    
    ax.set_xlabel(r'Dissipation $\gamma$')
    ax.set_ylabel('Escape Probability')
    ax.set_title('Robust Basin Contraction Across Domains')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Save figure
    figures_dir = os.path.join(parent_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "fig_domain_robustness.pdf"))
    
    print("\n" + "="*60)
    print("[OK] ANALYSIS COMPLETE")
    print("="*60)
    print("SUMMARY:")
    for domain_name, fractions in results.items():
        reduction = fractions[0] / fractions[-1] if fractions[-1] > 0 else float('inf')
        print(f"  {domain_name}: {fractions[0]:.1%} -> {fractions[-1]:.1%} " +
              f"(reduction {reduction:.1f}x)")
    print("="*60)
    
    # plt.show()
    plt.close()
