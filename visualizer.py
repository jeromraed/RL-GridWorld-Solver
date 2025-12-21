import numpy as np
import environment as env

def print_results(r1, r2, policy, V=None):
    """
    Prints a single policy grid. 
    Optionally prints the Value grid (V) if provided.
    """
    symbols = {'UP': '^', 'DOWN': 'v', 'LEFT': '<', 'RIGHT': '>'}
    
    print(f"\n{'-'*40}")
    print(f"Results for R1={r1}, R2={r2}")
    print(f"{'-'*40}")

    # 1. Print Values (Optional, good for debugging)
    if V is not None:
        print("Final Values (V):")
        # Print row by row formatted nicely
        for row in V:
            print("  " + "  ".join(f"{val:6.2f}" for val in row))
        print("")
    
    # 2. Print Policy
    print("Optimal Policy:")
    for i in range(env.GRID_SIZE):
        row_str = "|"
        for j in range(env.GRID_SIZE):
            row_str += f" {symbols[policy[i, j]]} |"
        print(row_str)
    print("-" * 21)

def compare_policies(r1, r2, policy_vi, policy_pi):
    """
    Prints two 5x5 policy grids side-by-side for easy comparison.
    """
    symbols = {'UP': '^', 'DOWN': 'v', 'LEFT': '<', 'RIGHT': '>'}
    
    print(f"\n{'='*65}")
    print(f"Comparison for Scenario: R1={r1}, R2={r2}")
    print(f"{'='*65}")
    print(f"{'Value Iteration':<30} | {'Policy Iteration':<30}")
    print("-" * 31 + "+" + "-" * 31)
    
    matches = True
    
    for i in range(env.GRID_SIZE):
        # Build string for Value Iteration row
        row_vi = "|"
        for j in range(env.GRID_SIZE):
            row_vi += f" {symbols[policy_vi[i, j]]} |"
            
        # Build string for Policy Iteration row
        row_pi = "|"
        for j in range(env.GRID_SIZE):
            row_pi += f" {symbols[policy_pi[i, j]]} |"
            
            # Check for differences
            if policy_vi[i, j] != policy_pi[i, j]:
                matches = False
        
        # Print combined row
        print(f"{row_vi:<30} | {row_pi:<30}")
    
    print("-" * 63)
    if matches:
        print(">> VERDICT: Policies are IDENTICAL")
    else:
        print(">> VERDICT: Policies DIFFER (Check implementation)")