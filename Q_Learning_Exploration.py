import numpy as np
import warehouse_gridworld_domain_random as wg
import matplotlib.pyplot as plt

# =========================
# 1. Random Seed
# =========================
SEED = 10000
np.random.seed(SEED)

# Env Setup (pass SEED into environment for reproducibility)
game = wg.WarehouseGridWorld(seed=SEED)
screen, clock, font, small_font = wg.setup_pygame()
state_size = game.get_state_space_size()
action_size = game.get_action_space_size()

# Q-table & N-table (Visit Counts) Initialization
q_values = np.zeros((state_size, action_size))
n_values = np.zeros((state_size, action_size))  # Visit counts for each state-action pair

# Learning Parameters
gamma = 0.9
alpha = 0.3
episodes = 500
k = 1  # Exploration constant (a.k.a. c in the assignment)

# =========================
# Helper: valid action indices
# =========================
def valid_action_indices(state):
    """Return indices of valid actions that do not hit walls/shelves."""
    valid = game.valid_actions(state)
    return [wg.ACTIONS.index(a) for a in valid]

def choose_action_with_exploration_bonus(state, state_index):
    """
    Select action using exploration bonus:
    f(Q(s,a), N(s,a)) = Q(s,a) + k / sqrt(N(s,a) + 1)

    Note: Only consider valid actions to avoid invalid_move dominating learning.
    """
    valid_idx = valid_action_indices(state)

    q_s = q_values[state_index, valid_idx]
    n_s = n_values[state_index, valid_idx]

    exploration_values = q_s + (k / np.sqrt(n_s + 1))

    max_value = np.max(exploration_values)
    best_local = np.where(exploration_values == max_value)[0]

    chosen_local = np.random.choice(best_local)
    return valid_idx[chosen_local]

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

        # Step 1: choose action using exploration bonus (valid actions only)
        action_index = choose_action_with_exploration_bonus(state, current_state_index)
        action = wg.ACTIONS[action_index]

        # Increment visit count for (s, a)
        n_values[current_state_index, action_index] += 1

        # Step 2: take action
        res = game.step(action)
        next_state = res.state
        reward = res.reward
        episode_reward += reward
        done = res.done

        # Strict success definition: episode ends by returning to dock after delivery
        if done and res.info.get("event") == "return_to_dock":
            is_success = True

        next_state_index = game.state_to_index(next_state)

        # Step 3: compute target (Bellman update)
        if done:
            target = reward
        else:
            target = reward + gamma * np.max(q_values[next_state_index])

        # Step 4: update Q-value
        q_values[current_state_index, action_index] = (1 - alpha) * q_values[current_state_index, action_index] + alpha * target

        # Step 5: move to next state
        state = next_state

    q_rewards.append(episode_reward)
    success_history.append(1 if is_success else 0)

# Metrics summary (training-time)
tail_len = min(100, len(success_history))
overall_success_rate = sum(success_history) / episodes * 100
last_100_success_rate = sum(success_history[-tail_len:]) / tail_len * 100

print(f"\n=== Q-learning (Exploration Bonus) Results ===\n")
print(f"Random Seed         : {SEED}")
print(f"k (exploration const): {k}")
print(f"Overall Success     : {overall_success_rate:.2f}%")
print(f"Last 100 Eps Success: {last_100_success_rate:.2f}% (Metric of Convergence)")
print("-----------------------------")

# =========================
# Plot
# =========================
plt.figure(figsize=(12, 8))

window_size = 10
smoothed_rewards = np.convolve(q_rewards, np.ones(window_size) / window_size, mode="valid")

plt.plot(range(1, episodes + 1), q_rewards, alpha=0.3, color="green", label="Raw Reward")
plt.plot(range(window_size, episodes + 1), smoothed_rewards, color="darkgreen", label=f"Smoothed Reward (MA={window_size})")

plt.title(f"Cumulative Reward vs Episode (Exploration Bonus, k={k}, Seed={SEED})")
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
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