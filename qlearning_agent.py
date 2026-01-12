import numpy as np
import random
from typing import List
import matplotlib.pyplot as plt
from state_discretizer import StateDiscretizer

class QLearningAgent:
    """
    Q-Learning agent for line following.
    Learns which actions to take in each state to maximize reward.
    """
    
    def __init__(self, num_actions: int = 5, learning_rate: float = 0.1, 
                 discount_factor: float = 0.9, exploration_rate: float = 0.3):
        
        # Initialize discretizer
        self.discretizer = StateDiscretizer()
        self.num_states = self.discretizer.total_states  # 27
        self.num_actions = num_actions  # 5
        
        # Q-table: states × actions matrix
        # Initially all zeros (agent knows nothing)
        self.q_table = np.zeros((self.num_states, self.num_actions))
        
        # Learning parameters
        self.learning_rate = learning_rate    # α - how fast to learn
        self.discount_factor = discount_factor  # γ - importance of future rewards
        self.exploration_rate = exploration_rate  # ε - chance to explore
        
        # For tracking learning progress
        self.training_history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'exploration_rates': []
        }
        
        # Action names for display
        self.action_names = {
            0: "Sharp Left",
            1: "Slight Left",
            2: "Straight",
            3: "Slight Right",
            4: "Sharp Right"
        }
    
    def choose_action(self, state_index: int, training: bool = True) -> int:
        """
        Choose an action using ε-greedy policy.
        
        Args:
            state_index: Current state (0-26)
            training: If True, use exploration; if False, always use best action
        
        Returns:
            Action index (0-4)
        """
        if training and random.random() < self.exploration_rate:
            # EXPLORE: Choose random action
            return random.randint(0, self.num_actions - 1)
        else:
            # EXPLOIT: Choose best known action
            # If multiple actions have same Q-value, choose randomly among them
            q_values = self.q_table[state_index]
            max_q = np.max(q_values)
            best_actions = np.where(q_values == max_q)[0]
            return random.choice(best_actions)
    
    def update_q_table(self, state: int, action: int, reward: float, next_state: int):
        """
        Update Q-table using Q-learning update rule.
        
        Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]
        
        Where:
          s: current state
          a: action taken
          r: reward received
          s': next state
          α: learning rate
          γ: discount factor
        """
        # Current Q-value
        current_q = self.q_table[state, action]
        
        # Best Q-value in next state
        max_next_q = np.max(self.q_table[next_state])
        
        # Q-learning update
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )
        
        # Update the Q-table
        self.q_table[state, action] = new_q
    
    def decay_exploration(self, decay_rate: float = 0.995, min_exploration: float = 0.01):
        """
        Reduce exploration rate over time.
        """
        self.exploration_rate = max(min_exploration, self.exploration_rate * decay_rate)
    
    def get_state_from_sensors(self, sensors: List[int]) -> int:
        """
        Convert sensor readings to state index.
        """
        return self.discretizer.discretize_state(sensors)
    
    def print_q_table(self, top_n: int = 10):
        """
        Print the Q-table in a readable format (top N states).
        """
        print("Q-Table (Top {} States by Maximum Q-Value):".format(top_n))
        print("=" * 90)
        print("State | Pattern | Action Values (SharpL, SlightL, Straight, SlightR, SharpR)")
        print("-" * 90)
        
        # Get states sorted by their maximum Q-value
        max_q_values = np.max(self.q_table, axis=1)
        sorted_states = np.argsort(max_q_values)[::-1]  # Descending
        
        for i in range(min(top_n, self.num_states)):
            state = sorted_states[i]
            pattern = self.discretizer.get_sensor_pattern(state)
            q_values = self.q_table[state]
            
            # Format Q-values nicely
            q_str = "  ".join([f"{q:6.3f}" for q in q_values])
            
            # Highlight best action
            best_action = np.argmax(q_values)
            action_name = self.action_names[best_action]
            
            print(f"{state:5d} | {pattern}    | {q_str}  → Best: {action_name}")
    
    def visualize_learning(self):
        """
        Plot learning progress.
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Episode rewards
        axes[0, 0].plot(self.training_history['episode_rewards'])
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].set_title('Reward per Episode')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Moving average of rewards (smoothed)
        window = max(1, len(self.training_history['episode_rewards']) // 20)
        if window > 1:
            moving_avg = np.convolve(
                self.training_history['episode_rewards'], 
                np.ones(window)/window, 
                mode='valid'
            )
            axes[0, 0].plot(range(window-1, len(self.training_history['episode_rewards'])), 
                          moving_avg, 'r-', linewidth=2, label=f'Moving Avg (window={window})')
            axes[0, 0].legend()
        
        # Episode lengths
        axes[0, 1].plot(self.training_history['episode_lengths'])
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Steps')
        axes[0, 1].set_title('Episode Length')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Exploration rate
        axes[1, 0].plot(self.training_history['exploration_rates'])
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Exploration Rate (ε)')
        axes[1, 0].set_title('Exploration Rate Decay')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Q-value heatmap (last episode)
        if len(self.training_history['episode_rewards']) > 0:
            im = axes[1, 1].imshow(self.q_table.T, aspect='auto', cmap='hot')
            axes[1, 1].set_xlabel('State (0-26)')
            axes[1, 1].set_ylabel('Action (0-4)')
            axes[1, 1].set_title('Q-Table Heatmap')
            plt.colorbar(im, ax=axes[1, 1], label='Q-Value')
        
        plt.tight_layout()
        plt.show()
    
    def save_q_table(self, filename: str = 'q_table.npy'):
        """Save Q-table to file."""
        np.save(filename, self.q_table)
        print(f"Q-table saved to {filename}")
    
    def load_q_table(self, filename: str = 'q_table.npy'):
        """Load Q-table from file."""
        self.q_table = np.load(filename)
        print(f"Q-table loaded from {filename}")
    
    def test_agent(self, simulator, num_episodes: int = 3, max_steps: int = 100):
        """
        Test the trained agent without exploration.
        """
        print("Testing trained agent (no exploration):")
        print("=" * 60)
        
        for episode in range(num_episodes):
            sensors = simulator.reset()
            state = self.get_state_from_sensors(sensors)
            total_reward = 0
            
            print(f"\nEpisode {episode + 1}:")
            print("-" * 40)
            
            for step in range(max_steps):
                # Choose best action (no exploration)
                action = self.choose_action(state, training=False)
                
                # Take action
                sensors, reward, done = simulator.step(action)
                next_state = self.get_state_from_sensors(sensors)
                total_reward += reward
                
                # Display
                pattern = self.discretizer.get_sensor_pattern(state)
                action_name = self.action_names[action]
                print(f"Step {step:3d}: State {state:2d} {pattern} → {action_name:12} "
                      f"→ Reward: {reward:5.2f}")
                
                # Update state
                state = next_state
                
                if done:
                    print(f"Episode ended at step {step}")
                    break
            
            print(f"Total reward: {total_reward:.2f}")
            print(f"Average reward per step: {total_reward/(step+1):.2f}")


if __name__ == "__main__":
    print("Testing QLearningAgent...")
    print("=" * 60)
    
    # Create agent
    agent = QLearningAgent()
    
    print(f"Number of states: {agent.num_states}")
    print(f"Number of actions: {agent.num_actions}")
    print(f"Q-table shape: {agent.q_table.shape}")
    print()
