import numpy as np

# Configuration
GAMMA = 0.95
ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']
GRID_SIZE = 5

def is_terminal(i,j):
    return (i==0 and j==0) or (i==0 and j==4)

def get_rewards(r1, r2):
    """
    Constructs the 5x5 reward grid based on R1 and R2.
    Row 0: R1, 1, 0, -1, R2
    Rows 1-4: 2, 1, 0, -1, -2
    """
    grid = np.array([
        [r1, 1, 0, -1, r2],
        [2,  1, 0, -1, -2],
        [2,  1, 0, -1, -2],
        [2,  1, 0, -1, -2],
        [2,  1, 0, -1, -2]
    ], dtype=float)
    return grid

def step(i, j, action):
    """
    Returns the new (i, j) after trying to move.
    Handles wall collisions (bouncing back to same cell).
    """
    new_i, new_j = i, j
    if action == 'UP':    new_i = max(i - 1, 0)
    if action == 'DOWN':  new_i = min(i + 1, GRID_SIZE - 1)
    if action == 'LEFT':  new_j = max(j - 1, 0)
    if action == 'RIGHT': new_j = min(j + 1, GRID_SIZE - 1)
    return new_i, new_j

def get_transitions(i, j, intended_action):
    """
    Returns a list of tuples: (probability, next_i, next_j)
    based on the stochastic transition model:
    - 0.7 probability to intended direction
    - 0.1 probability to each of the other 3 directions
    """
    transitions = []
    
    for action in ACTIONS:
        prob = 0.7 if action == intended_action else 0.1
        new_i, new_j = step(i, j, action)
        transitions.append((prob, new_i, new_j))
        
    return transitions

# Optional: simple test when running this file directly
# if __name__ == "__main__":
#     print("Testing Transitions from (0,0) trying to go UP:")
#     print(get_transitions(0, 0, 'UP'))