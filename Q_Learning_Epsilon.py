import numpy as np
import warehouse_gridworld_domain_random as wg
import matplotlib.pyplot as plt

# =========================
# 1. Set Random Seed
# =========================
SEED = 99
np.random.seed(SEED)

# Env Setup (pass SEED into environment for exact reproducibility)
game = wg.WarehouseGridWorld(seed=SEED) 
screen, clock, font, small_font = wg.setup_pygame()
state_size = game.get_state_space_size()
action_size = game.get_action_space_size()

# Q-table Initialization
q_values = np.zeros((state_size, action_size))
  
# Learning Parameters
gamma = 0.9
alpha = 0.3

# Epsilon Decay Parameters
epsilon = 1.0           
epsilon_min = 0.01      
epsilon_decay = 0.99  
episodes = 500  

# =========================
# Helper Function: Get valid action indices
# =========================
def valid_action_indices(state):
    """Return indices of all valid actions that do not hit walls/shelves for the current state."""
    valid = game.valid_actions(state)
    return [wg.ACTIONS.index(a) for a in valid]

def epsilon_greedy(state, current_epsilon):
    valid_idx = valid_action_indices(state) # Only choose among valid actions

    # Random exploration
    if np.random.rand() < current_epsilon:
        return np.random.choice(valid_idx)
    # Greedy exploitation
    else:
        state_idx = game.state_to_index(state)
        # Find the maximum Q-value among valid actions for the state and map back to the actual action_index
        best_local_idx = np.argmax(q_values[state_idx, valid_idx])
        return valid_idx[best_local_idx]

# =========================
# Q-learning Training Loop
# =========================
q_rewards = []
success_history = [] 

for ep in range(episodes):
    state = game.reset() 
    episode_reward = 0
    is_success = False

    while not game.is_terminal():
        current_state_index = game.state_to_index(state)

        # Use the updated epsilon_greedy that includes valid action validation
        action_index = epsilon_greedy(state, epsilon)
        action = wg.ACTIONS[action_index]

        res = game.step(action)
        next_state = res.state
        reward = res.reward
        episode_reward += reward
        done = res.done
        
        # Strict success definition: reached terminal state AND event is "return_to_dock"
        if done and res.info.get("event") == "return_to_dock":
            is_success = True

        next_state_index = game.state_to_index(next_state)

        if done:
            target = reward  
        else:
            target = reward + gamma * np.max(q_values[next_state_index])

        q_values[current_state_index, action_index] = (1 - alpha) * q_values[current_state_index, action_index] + alpha * target
        state = next_state
    
    q_rewards.append(episode_reward)
    success_history.append(1 if is_success else 0)
    
    # Use max() to ensure numerical safety, making the code more concise
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

# Use safe array slicing to prevent errors when episodes < 100
tail_len = min(100, len(success_history))
overall_success_rate = sum(success_history) / episodes * 100
last_100_success_rate = sum(success_history[-tail_len:]) / tail_len * 100

print(f"\n=== Q-learning (Epsilon-Greedy) Results ===\n")
print(f"Random Seed        : {SEED}")
print(f"Overall Success    : {overall_success_rate:.2f}%")
print(f"Last 100 Eps Success: {last_100_success_rate:.2f}% (Metric of Convergence)")
print("-----------------------------")

# =========================
# Plotting Section
# =========================
plt.figure(figsize=(12,8))

window_size = 10
smoothed_rewards = np.convolve(q_rewards, np.ones(window_size)/window_size, mode='valid')

plt.plot(range(1, episodes + 1), q_rewards, alpha=0.3, color='blue', label='Raw Reward')
plt.plot(range(window_size, episodes + 1), smoothed_rewards, color='darkblue', label=f'Smoothed Reward (MA={window_size})')

plt.title(f'Cumulative Reward vs Episode (Epsilon-Greedy, Seed={SEED})')
plt.xlabel('Episode')
plt.ylabel('Cumulative Reward')
plt.legend()
plt.grid(True)
plt.show(block=False)

# =========================
# Demo phase (avoid infinite loop)
# =========================
state = game.reset()
running = True

while running:
    for event in wg.pygame.event.get():
        if event.type == wg.pygame.QUIT:
            running = False

    if game.is_terminal():
        state = game.reset()
        wg.pygame.time.wait(1000)
        continue

    cur_state_index = game.state_to_index(state)
    valid_idx = valid_action_indices(state)
    best_local_idx = np.argmax(q_values[cur_state_index, valid_idx])
    action_index = valid_idx[best_local_idx]

    action = wg.ACTIONS[action_index]
    res = game.step(action)
    state = res.state

    wg.draw_grid(game, screen, font, small_font)
    wg.pygame.display.flip()

    plt.pause(0.001)
    clock.tick(15)

wg.pygame.quit()

# Optional: keep plot open even after pygame quits
plt.ioff()
plt.show()


