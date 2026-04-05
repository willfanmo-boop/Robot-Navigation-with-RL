# Warehouse Gridworld Q-Learning (Assignment 2)

This repository contains an implementation of **Reinforcement Learning** algorithms—specifically Q-Learning—applied to a custom **Warehouse Gridworld** environment. The primary objective of this assignment is to train an autonomous agent to navigate a warehouse, pick up packages, deliver them, and return to the dock while avoiding obstacles and optimizing its path.

## 📂 Project Structure & File Descriptions

- **`warehouse_gridworld_domain_random.py`**
  This file serves as the environment simulation defining `WarehouseGridWorld`. It manages the rules, state transitions, and reward architecture.
  - **Grid Details**: A 10x10 interactive layout containing Shelves (impassable obstacles), Congestion zones (high penalty), and three specific task zones: Pickup, Packing, and Dock.
  - **State Space**: Consists of the robot's (x,y) position combined with its current package-handling status (has_package, delivered).
  - **Visualization**: Built-in `pygame` support gives a graphical representation of the grid. It also includes an interactive manual mode for debugging.

- **`Q_Learning_Epsilon.py`**
  The core Q-Learning implementation utilizing a standard **Epsilon-Greedy ($\epsilon$-greedy) algorithm**.
  - **Strategy**: The agent explores random movements with a fixed probability ($\epsilon$) and exploits the current best known action (derived from the max Q-Value) with a probability of $1 - \epsilon$.
  - This script trains the agent by repeatedly running episodes until the Q-table converges on an optimal policy.

- **`Q_Learning_Exploration.py`**
  An alternative implementation of the Q-Learning algorithm focused on **advanced exploration techniques**. 
  - Instead of a fixed $\epsilon$ value, this script generally utilizes an **Epsilon-Decay schedule** (where exploration frequency drops over time as the agent learns) or other statistical exploration variance methods to improve learning efficiency and find optimal paths more reliably.

## 🚀 How to Run the Project

Ensure you have the necessary dependencies installed (`numpy` and `pygame`):

```bash
pip install numpy pygame
```

### 1. Manual Environment Testing
You can manually explore the gridworld to understand the penalties, boundaries, and layout using keyboard arrow keys:
```bash
python warehouse_gridworld_domain_random.py
```
*(Controls: `Arrow keys` to move, `R` to reset, `N` for new layout, `ESC` to quit)*

### 2. Training the Agent
To start the machine learning training loops, execute either of the algorithm scripts. They will typically output the score progression and may trigger the `pygame` visualization depending on your internal settings.

```bash
# Run standard epsilon-greedy Q-Learning
python Q_Learning_Epsilon.py

# Run Q-Learning with advanced exploration/decay
python Q_Learning_Exploration.py
```
