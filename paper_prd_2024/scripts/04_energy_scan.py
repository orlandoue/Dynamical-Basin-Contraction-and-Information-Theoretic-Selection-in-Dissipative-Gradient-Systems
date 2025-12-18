import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import sys
import os

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, 'src'))

from potentials import V_prime_double_well

# --- CONFIGURATION ---
save_folder = os.path.join(parent_dir, "data")
os.makedirs(save_folder, exist_ok=True)

# Physical parameters
u_saddle = 0.209
t0 = 5.0
pulse_width_factor = 2.0
T = 30.0
rtol = 1e-8
atol = 1e-10

# --- AUXILIARY FUNCTIONS ---
def pulse(t, F):
    return F * np.exp(-pulse_width_factor * (t - t0)**2)

def rhs(t, y, gamma, F):
    u, v = y
    return [v, pulse(t, F) - V_prime_double_well(u) - gamma * v]

def make_event(threshold):
    def event_fn(t, y): 
        return y[0] - threshold
    event_fn.terminal = True
    event_fn.direction = 1.0
    return event_fn

def simulate_once(gamma, F):
    """Simulates once and checks for escape"""
    y0 = [0.0, 0.0]
    delta = 0.02
    event = make_event(u_saddle + delta)
    
    try:
        sol = solve_ivp(lambda t,y: rhs(t,y,gamma,F), [0, T], y0,
                        method='Radau', events=event, rtol=rtol, atol=atol)
    except:
        return {"success": False, "crossed": False}
    
    crossed = (len(sol.t_events[0]) > 0)
    if crossed:
        t_cross = sol.t_events[0][0]
        if t_cross > T - 1.0: 
            crossed = False  # Crossed too late
    
    return {"success": True, "crossed": crossed}

def find_critical_energy(gamma):
    """Finds critical energy for a given gamma"""
    # Binary search for critical F
    F_min, F_max = 0.0, 50.0
    
    # Check if F_max works
    if not simulate_once(gamma, F_max)["crossed"]:
        return {"gamma": gamma, "E_c": np.nan, "found": False}
    
    # Bisection
    for _ in range(15):
        F_mid = (F_min + F_max) / 2
        if simulate_once(gamma, F_mid)["crossed"]:
            F_max = F_mid
        else:
            F_min = F_mid
    
    F_crit = F_max
    
    # Calculate transferred energy
    t_eval = np.linspace(0, T, 2000)
    sol = solve_ivp(lambda t,y: rhs(t,y,gamma,F_crit), [0, T], [0.0, 0.0], t_eval=t_eval)
    
    u_dot = sol.y[1]
    F_t = np.array([pulse(t, F_crit) for t in t_eval])
    W = np.trapz(F_t * u_dot, t_eval)
    
    return {"gamma": gamma, "E_c": W, "found": True}

# --- MAIN ---
print("="*60)
print("[START] CRITICAL ENERGY SCAN")
print("="*60)

# Gamma values to explore
gammas = np.concatenate([
    np.linspace(0.01, 0.3, 10),
    np.linspace(0.31, 0.6, 10),
    np.linspace(0.61, 1.0, 10)
])

results = []
for i, gamma in enumerate(gammas):
    print(f"  Processing gamma={gamma:.3f} ({i+1}/{len(gammas)})")
    result = find_critical_energy(gamma)
    results.append(result)

# Separate valid and invalid results
valid_results = [r for r in results if r["found"]]
invalid_gammas = [r["gamma"] for r in results if not r["found"]]

if invalid_gammas:
    print(f"\n[WARN] Wall detected approx at gamma ~ {min(invalid_gammas):.3f}")

# Prepare data for plotting
gamma_vals = [r["gamma"] for r in valid_results]
E_c_vals = [r["E_c"] for r in valid_results]

# Plot
plt.figure(figsize=(8, 5))
plt.plot(gamma_vals, E_c_vals, 'o-', linewidth=2, markersize=5, color='blue')
plt.xlabel(r'Dissipation $\gamma$')
plt.ylabel(r'Critical Energy $E_c$')
plt.title('Saturation of Critical Energy for Escape')
plt.grid(True, alpha=0.3)

# Save figure
figures_dir = os.path.join(parent_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)
plt.savefig(os.path.join(figures_dir, 'fig_energy_saturation.pdf'))

# Save data
import pandas as pd
df = pd.DataFrame(results)
df.to_csv(os.path.join(save_folder, 'energy_scan_data.csv'), index=False)

# plt.show()  # Disabled for automatic execution
plt.close()

print(f"\n[OK] Data saved at: {os.path.join(save_folder, 'energy_scan_data.csv')}")
print(f"[OK] Figure saved at: {os.path.join(figures_dir, 'fig_energy_saturation.pdf')}")