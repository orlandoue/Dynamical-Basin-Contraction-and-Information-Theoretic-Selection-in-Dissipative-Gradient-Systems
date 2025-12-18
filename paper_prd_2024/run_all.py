#!/usr/bin/env python3
"""
MASTER SCRIPT: Reproduce all figures and results from the paper.
"Dynamical Basin Contraction and Information-Theoretic Selection in Dissipative Gradient Systems"

Execute with: python run_all.py
"""
import matplotlib
matplotlib.use('Agg')  # Backend NO interactivo - Para evitar ventanas emergentes

import subprocess
import time
import os
import sys
import traceback

# ============================================================================
# CONFIGURATION
# ============================================================================

# Scripts in EXECUTION ORDER
SCRIPTS = [
    "01_potential_profile.py",
    "02_phase_topology.py", 
    "03_basin_collapse.py",
    "04_energy_scan.py",
    "05_support_collapse.py",
    "06_universality.py",
    "07_fisher_extremality.py",
    "08_nongradient_control.py",
    "09_domain_robustness.py"
]

# Estimated times (just for user info, enforced limits removed)
ESTIMATED_TIMES = {
    "01_potential_profile.py": 2,
    "02_phase_topology.py": 5,
    "03_basin_collapse.py": 180,
    "04_energy_scan.py": 300,
    "05_support_collapse.py": 600, # Increased estimate
    "06_universality.py": 180,
    "07_fisher_extremality.py": 120,
    "08_nongradient_control.py": 120,
    "09_domain_robustness.py": 60
}

# ============================================================================
# AUXILIARY FUNCTIONS
# ============================================================================

def print_header():
    print("="*70)
    print("REPRODUCTION PACKAGE FOR:")
    print("'Dynamical Basin Contraction and Information-Theoretic Selection'")
    print("="*70)
    print(f"Author: Orlando Miguel Urbina Gonzalez")
    print(f"Affiliation: Pontificia Universidad Catolica de Chile")
    print("="*70)

def print_footer(successful, total, total_time, figures_dir, data_dir):
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Scripts executed: {successful}/{total}")
    print(f"Total time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    
    if successful == total:
        print("\n[OK] FULL REPRODUCTION SUCCESSFUL")
        print(f"[DIR] Figures saved to: {os.path.abspath(figures_dir)}")
        print(f"[DIR] Data saved to:   {os.path.abspath(data_dir)}")
        print("\nThe reproduction package is ready for submission to PRD.")
    else:
        print(f"\n[WARN] PARTIAL REPRODUCTION ({successful}/{total} scripts)")
        print("Check error messages above and fix before submission.")
    
    print("="*70)

def create_directories():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    return "figures", "data"

def check_script_exists(script_name):
    script_path = os.path.join("scripts", script_name)
    if not os.path.exists(script_path):
        raise FileNotFoundError(f"Script not found: {script_path}")
    return script_path

def run_script(script_name, script_path):
    print(f"  -> Executing: {script_name}")
    
    est_time = ESTIMATED_TIMES.get(script_name, 30)
    if est_time > 60:
        print(f"    Time: Estimated: {est_time//60} min {est_time%60} sec")
    else:
        print(f"    Time: Estimated: {est_time} sec")
    
    start_time = time.time()
    
    try:
        # EXECUTE SCRIPT WITHOUT TIMEOUT
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            cwd=os.getcwd(),
            # timeout parameter REMOVED to allow infinite execution time
        )
        
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"    [OK] Completed in {elapsed:.1f}s")
            
            # Show clean output
            if result.stdout and len(result.stdout.strip()) > 0:
                for line in result.stdout.strip().split('\n'):
                    line = line.strip()
                    if line and not line.startswith("Warning") and not line.startswith("UserWarning"):
                        # Check for keywords to print relevant info
                        if line.startswith("[OK]") or "[OK]" in line:
                            print(f"      {line}")
                        elif "saved" in line.lower():
                            print(f"      {line}")
                        elif "=" in line and len(line) > 20:
                            print(f"      {line}")
            
            return True, elapsed, None
            
        else:
            print(f"    [ERROR] Failed after {elapsed:.1f}s")
            
            if result.stderr:
                error_lines = result.stderr.strip().split('\n')
                print(f"    Error output:")
                for line in error_lines[-10:]: # Show last 10 lines of error
                    if line.strip():
                        print(f"      {line}")
            
            return False, elapsed, result.stderr
            
    except KeyboardInterrupt:
        raise
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"    [WARN] Unexpected error: {e}")
        return False, elapsed, str(e)

def estimate_total_time():
    total = sum(ESTIMATED_TIMES.get(script, 30) for script in SCRIPTS)
    return total

# ============================================================================
# MAIN
# ============================================================================

def main():
    print_header()
    
    figures_dir, data_dir = create_directories()
    
    total_est_time = estimate_total_time()
    print(f"\nWill execute {len(SCRIPTS)} scripts in order...")
    print(f"Total estimated time: {total_est_time//60} min {total_est_time%60} sec")
    print("(Note: Execution might take longer if CPU is busy)\n")
    
    successful = 0
    total_start = time.time()
    failed_scripts = []
    
    for i, script in enumerate(SCRIPTS, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(SCRIPTS)}] {script}")
        print(f"{'='*60}")
        
        try:
            script_path = check_script_exists(script)
            success, elapsed, error = run_script(script, script_path)
            
            if success:
                successful += 1
            else:
                failed_scripts.append((script, error))
                print(f"\n[WARN] Script {script} failed.")
                # Optional: break here if you want to stop on first error
                # break 
                    
        except FileNotFoundError as e:
            print(f"    [ERROR] {e}")
            failed_scripts.append((script, str(e)))
            break
        except KeyboardInterrupt:
            print("\n[WARN] Execution interrupted by user (Ctrl+C).")
            break
        except Exception as e:
            print(f"    [WARN] Unexpected error: {e}")
            failed_scripts.append((script, str(e)))
            break
    
    total_time = time.time() - total_start
    
    print_footer(successful, len(SCRIPTS), total_time, figures_dir, data_dir)
    
    if failed_scripts:
        print("\n[WARN] FAILED SCRIPTS:")
        for script, error in failed_scripts:
            # Safe slice for error printing
            err_msg = str(error)
            print(f"  - {script}: {err_msg[:100]}...")
    
    if successful > 0:
        print("\n[INFO] GENERATED FILES CHECK:")
        
        if os.path.exists(figures_dir):
            figures = os.listdir(figures_dir)
            pdf_figures = [f for f in figures if f.endswith('.pdf')]
            print(f"  Figures: {len(pdf_figures)} PDF files")
            
            expected_figures = [
                "fig_potential_profile.pdf",
                "fig_phase_space_topology.pdf", 
                "fig_basin_collapse.pdf",
                "fig_energy_saturation.pdf",
                "fig_support_collapse.pdf",
                "fig_universality.pdf",
                "fig_fisher_extremality.pdf",
                "fig_domain_robustness.pdf"
            ]
            
            for fig in expected_figures:
                status = "[OK]" if fig in figures else "[MISSING]"
                print(f"    {status} {fig}")
        
        if os.path.exists(data_dir):
            data_files = os.listdir(data_dir)
            print(f"  Data: {len(data_files)} file(s)")
            for file in data_files:
                print(f"    [FILE] {file}")

if __name__ == "__main__":
    main()
    main()