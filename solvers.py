import numpy as np
import environment as env

def extract_policy(V, rewards):
    """
    Greedy policy extraction:
    Returns the best action for every state given the value function V.
    """
    policy = np.empty((env.GRID_SIZE, env.GRID_SIZE), dtype=object)
    
    for i in range(env.GRID_SIZE):
        for j in range(env.GRID_SIZE):
            if env.is_terminal(i,j):
                policy[i,j]='Terminal'
                continue
        
            best_action = None
            best_q_value = float('-inf')
            for action in env.ACTIONS:
                val = 0
                transitions = env.get_transitions(i, j, action)
                for prob, ni, nj in transitions:
                    r_next = rewards[ni, nj]
                    val += prob * (r_next + env.GAMMA * V[ni, nj])
                
                if val > best_q_value:
                    best_q_value = val
                    best_action = action
            
            policy[i, j] = best_action
            
    return policy

def value_iteration(r1, r2, threshold=1e-10):
    """
    Standard Value Iteration algorithm.
    """
    rewards = env.get_rewards(r1, r2)
    V = np.zeros((env.GRID_SIZE, env.GRID_SIZE))
    
    while True:
        delta = 0
        new_V = np.copy(V)
        
        for i in range(env.GRID_SIZE):
            for j in range(env.GRID_SIZE):
                if env.is_terminal(i,j):
                    continue

                action_values = []
                for action in env.ACTIONS:
                    expected_val = 0
                    transitions = env.get_transitions(i, j, action)
                    
                    for prob, ni, nj in transitions:
                        r_next = rewards[ni, nj]
                        expected_val += prob * (r_next + env.GAMMA * V[ni, nj])
                    action_values.append(expected_val)
                
                best_val = max(action_values)
                new_V[i, j] = best_val
                delta = max(delta, abs(best_val - V[i, j]))
        
        V = new_V
        if delta < threshold:
            break
            
    return V, extract_policy(V, rewards)

# --- BONUS: POLICY ITERATION ---
def policy_iteration(r1, r2):
    """
    Policy Iteration algorithm (for the Bonus).
    Starts with a random policy and improves it until stable.
    """
    rewards = env.get_rewards(r1, r2)
    
    # 1. Initialize random policy
    policy = np.random.choice(env.ACTIONS, (env.GRID_SIZE, env.GRID_SIZE))
    for i in range(env.GRID_SIZE):
        for j in range(env.GRID_SIZE):
            if env.is_terminal(i,j):
                policy[i,j]='Terminal'
    V = np.zeros((env.GRID_SIZE, env.GRID_SIZE))
    
    while True:
        # 2. Policy Evaluation
        # Run until V converges for THIS specific policy
        while True:
            delta = 0
            new_V = np.copy(V)
            for i in range(env.GRID_SIZE):
                for j in range(env.GRID_SIZE):
                    if env.is_terminal(i,j):
                        continue
                    action = policy[i, j]
                    val = 0
                    transitions = env.get_transitions(i, j, action)
                    for prob, ni, nj in transitions:
                        r_next = rewards[ni, nj]
                        val += prob * (r_next + env.GAMMA * V[ni, nj])
                    
                    new_V[i, j] = val
                    delta = max(delta, abs(val - V[i, j]))
            
            V = new_V
            if delta < 1e-10:
                break
        
        # 3. Policy Improvement
        # Extract the greedy policy from the new V
        new_policy = extract_policy(V, rewards)
        
        # If policy hasn't changed, we are done
        if np.array_equal(new_policy, policy):
            break
            
        policy = new_policy
        
    return V, policy