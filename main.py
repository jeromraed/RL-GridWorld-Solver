import solvers
import visualizer

def run_assignment():
    scenarios = [
        (100, 110),
        (10, 100),
        (1, 10),
        (10, 15)
    ]

    # --- PART 1: VALUE ITERATION ---
    print("\n" + "="*40)
    print("RUNNING VALUE ITERATION")
    print("="*40)
    for r1, r2 in scenarios:
        V, pi = solvers.value_iteration(r1, r2)
        # Pass 'V' to see the values, or None to hide them
        visualizer.print_results(r1, r2, pi, V=V)
    
    # --- PART 2: POLICY ITERATION (BONUS) ---
    print("\n" + "="*40)
    print("BONUS: RUNNING POLICY ITERATION")
    print("="*40)
    for r1, r2 in scenarios:
        V, pi = solvers.policy_iteration(r1, r2)
        visualizer.print_results(r1, r2, pi, V=V)

    # --- PART 3: COMPARISON ---
    print("\n" + "="*40)
    print("COMPARING POLICIES (SANITY CHECK)")
    print("="*40)
    for r1, r2 in scenarios:
        # We re-run them quickly to get both policies for side-by-side view
        _, policy_vi = solvers.value_iteration(r1, r2)
        _, policy_pi = solvers.policy_iteration(r1, r2)
        visualizer.compare_policies(r1, r2, policy_vi, policy_pi)

if __name__ == "__main__":
    run_assignment()