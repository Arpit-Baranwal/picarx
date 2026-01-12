"""
Configuration parameters for Q-learning line follower.
"""

# ===== SIMULATOR PARAMETERS =====
SIM_DRIFT = 0.05
SIM_NOISE_STD = 8
MAX_POSITION = 10.0
ACTION_STRENGTH = 0.5

# ===== STATE DISCRETIZATION =====
LOW_THRESHOLD = 50      # Below this = on black line
HIGH_THRESHOLD = 150    # Above this = on white surface

# ===== Q-LEARNING PARAMETERS =====
LEARNING_RATE = 0.1      # α - Learning rate (0.1 = learn slowly)
DISCOUNT_FACTOR = 0.9    # γ - Discount factor (0.9 = value future rewards)
EXPLORATION_RATE = 0.3   # ε - Initial exploration rate (0.3 = 30% random)
EXPLORATION_DECAY = 0.995 # How fast epsilon decays each episode
MIN_EXPLORATION = 0.01   # Minimum exploration rate

# ===== TRAINING PARAMETERS =====
EPISODES = 1000          # Number of training episodes
MAX_STEPS_PER_EPISODE = 500  # Maximum steps per episode

# ===== REWARD FUNCTION PARAMETERS =====
REWARD_ON_LINE = 2.0     # Reward for middle sensor on line
REWARD_SIDE_LINE = 0.5   # Reward for side sensor on line
PENALTY_OFF_LINE = -2.0  # Penalty for all sensors off line
PENALTY_JERKY = -0.3     # Penalty for large action changes
BONUS_SMOOTH = 0.1       # Bonus for same action as previous
BONUS_CONSECUTIVE = 0.5  # Bonus for staying centered multiple steps

# ===== ACTIONS =====
ACTIONS = {
    0: "Sharp left",
    1: "Slight left", 
    2: "Straight",
    3: "Slight right",
    4: "Sharp right"
}

NUM_ACTIONS = len(ACTIONS)