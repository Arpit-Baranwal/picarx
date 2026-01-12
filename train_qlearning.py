import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import time
from simulator import LineFollowingSimulator
from qlearning_agent import QLearningAgent
from state_discretizer import StateDiscretizer
import config

class TrainingManager:
    """
    Manages the training process for Q-learning line follower.
    """
    
    def __init__(self, agent: QLearningAgent, simulator: LineFollowingSimulator):
        self.agent = agent
        self.sim = simulator
        self.discretizer = StateDiscretizer()
        
        # Training parameters
        self.episodes = config.EPISODES
        self.max_steps = config.MAX_STEPS_PER_EPISODE
        
        # Enhanced reward function parameters
        self.consecutive_center_bonus = 0
        self.previous_action = None
        
    def calculate_reward(self, sensors: List[int], action: int, 
                         consecutive_centered: int) -> float:
        """
        Enhanced reward function for better learning.
        
        Args:
            sensors: Current sensor readings [L, M, R]
            action: Action taken
            consecutive_centered: How many steps the middle sensor has been on line
        
        Returns:
            Reward value
        """
        # Discretize sensors for reward calculation
        discrete_sensors = [self.discretizer.discretize_sensor(s) for s in sensors]
        L, M, R = discrete_sensors
        
        reward = 0.0
        
        # 1. PRIMARY REWARD: Position on line
        if M == 0:  # Middle sensor on line (BEST!)
            reward += 2.0
        elif L == 0 or R == 0:  # Side sensor on line (OK)
            reward += 0.5
        else:  # All sensors off line (BAD!)
            reward -= 2.0
        
        # 2. CONSECUTIVE CENTER BONUS: Reward staying centered
        if M == 0:
            self.consecutive_center_bonus += 1
            if self.consecutive_center_bonus > 5:
                reward += 0.5  # Bonus for staying centered
            if self.consecutive_center_bonus > 10:
                reward += 1.0  # Even bigger bonus
        else:
            self.consecutive_center_bonus = 0
        
        # 3. SMOOTHNESS PENALTY: Avoid jerky movements
        if self.previous_action is not None:
            action_change = abs(action - self.previous_action)
            if action_change == 0:  # Same action (good)
                reward += 0.1
            elif action_change == 1:  # Small change (ok)
                reward += 0.05
            elif action_change >= 3:  # Big change (jerky)
                reward -= 0.3
        
        self.previous_action = action
        
        # 4. PROGRESS BONUS: Encourage forward movement
        # (In real car, this would be based on actual movement)
        # For simulation, we reward staying on line
        if M == 0:
            reward += 0.05  # Small bonus for each step on line
        
        # 5. DANGER PENALTY: Getting close to losing line
        if L == 2 and R == 2:  # Both sides white
            reward -= 1.0
        
        # 6. EFFICIENCY PENALTY: Small penalty per step
        reward -= 0.02  # Encourages completing episode quickly
        
        return reward
    
    def run_episode(self, episode_num: int, render: bool = False) -> Tuple[float, int]:
        """
        Run a single training episode.
        
        Returns:
            (total_reward, steps_taken)
        """
        # Reset environment and agent tracking
        sensors = self.sim.reset()
        state = self.agent.get_state_from_sensors(sensors)
        total_reward = 0
        self.consecutive_center_bonus = 0
        self.previous_action = None
        
        if render:
            print(f"\nEpisode {episode_num + 1} starting...")
            print(f"Initial position: {self.sim.car_position:.2f}")
            print(f"Initial sensors: {sensors}")
        
        for step in range(self.max_steps):
            # Agent chooses action
            action = self.agent.choose_action(state, training=True)
            
            # Take action in environment
            sensors, _, done = self.sim.step(action)
            next_state = self.agent.get_state_from_sensors(sensors)
            
            # Calculate reward
            reward = self.calculate_reward(sensors, action, self.consecutive_center_bonus)
            total_reward += reward
            
            # Agent learns from experience
            self.agent.update_q_table(state, action, reward, next_state)
            
            # Move to next state
            state = next_state
            
            # Optional rendering
            if render and step % 10 == 0:
                pattern = self.discretizer.get_sensor_pattern(state)
                print(f"  Step {step}: State {state} {pattern}, "
                      f"Action {action}, Reward {reward:.2f}")
            
            # Check if episode should end
            if done:
                if render:
                    print(f"Episode ended at step {step}: Went off track")
                break
        
        # Decay exploration rate
        self.agent.decay_exploration()
        
        return total_reward, step + 1  # +1 because steps are 0-indexed
    
    def train(self, num_episodes: int = None, render_interval: int = 50):
        """
        Main training loop.
        
        Args:
            num_episodes: Number of episodes to train
            render_interval: Show details every N episodes
        """
        if num_episodes is None:
            num_episodes = self.episodes
        
        print("=" * 70)
        print("STARTING Q-LEARNING TRAINING")
        print("=" * 70)
        print(f"Episodes: {num_episodes}")
        print(f"States: {self.agent.num_states}")
        print(f"Actions: {self.agent.num_actions}")
        print(f"Learning rate (α): {self.agent.learning_rate}")
        print(f"Discount factor (γ): {self.agent.discount_factor}")
        print(f"Initial exploration (ε): {self.agent.exploration_rate}")
        print("=" * 70)
        
        start_time = time.time()
        
        for episode in range(num_episodes):
            # Determine if we should render this episode
            render = (episode % render_interval == 0) or (episode == num_episodes - 1)
            
            # Run episode
            episode_reward, episode_length = self.run_episode(episode, render=render)
            
            # Store history
            self.agent.training_history['episode_rewards'].append(episode_reward)
            self.agent.training_history['episode_lengths'].append(episode_length)
            self.agent.training_history['exploration_rates'].append(self.agent.exploration_rate)
            
            # Print progress
            if render or episode % 10 == 0:
                print(f"Episode {episode + 1:4d}/{num_episodes}: "
                      f"Reward = {episode_reward:7.2f}, "
                      f"Steps = {episode_length:3d}, "
                      f"ε = {self.agent.exploration_rate:.3f}")
        
        # Training complete
        end_time = time.time()
        training_time = end_time - start_time
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE!")
        print("=" * 70)
        print(f"Total training time: {training_time:.1f} seconds")
        print(f"Average time per episode: {training_time/num_episodes:.3f} seconds")
        
        # Calculate statistics
        rewards = self.agent.training_history['episode_rewards']
        lengths = self.agent.training_history['episode_lengths']
        
        print(f"\nFinal Statistics:")
        print(f"  Average reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
        print(f"  Best episode reward: {np.max(rewards):.2f}")
        print(f"  Average episode length: {np.mean(lengths):.1f} steps")
        print(f"  Final exploration rate: {self.agent.exploration_rate:.4f}")
        
        return self.agent
    
    def visualize_training_progress(self):
        """Create comprehensive training plots."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        rewards = self.agent.training_history['episode_rewards']
        lengths = self.agent.training_history['episode_lengths']
        exploration = self.agent.training_history['exploration_rates']
        
        # 1. Raw rewards
        axes[0, 0].plot(rewards, alpha=0.6)
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].set_title('Reward per Episode')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Moving average of rewards (smoothed)
        window = max(10, len(rewards) // 20)
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        axes[0, 1].plot(range(window-1, len(rewards)), moving_avg, 'r-', linewidth=2)
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Moving Average Reward')
        axes[0, 1].set_title(f'Reward Trend (window={window})')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Episode lengths
        axes[0, 2].plot(lengths, alpha=0.6)
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Steps')
        axes[0, 2].set_title('Episode Length')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Exploration rate decay
        axes[1, 0].plot(exploration)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Exploration Rate (ε)')
        axes[1, 0].set_title('Exploration Rate Decay')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Reward distribution histogram
        axes[1, 1].hist(rewards, bins=30, alpha=0.7, edgecolor='black')
        axes[1, 1].set_xlabel('Reward')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Reward Distribution')
        axes[1, 1].axvline(x=np.mean(rewards), color='r', linestyle='--', label=f'Mean: {np.mean(rewards):.1f}')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Q-table heatmap (final)
        im = axes[1, 2].imshow(self.agent.q_table.T, aspect='auto', cmap='hot')
        axes[1, 2].set_xlabel('State (0-26)')
        axes[1, 2].set_ylabel('Action (0-4)')
        axes[1, 2].set_title('Final Q-Table Heatmap')
        plt.colorbar(im, ax=axes[1, 2], label='Q-Value')
        
        plt.tight_layout()
        plt.show()
        
        # Additional plot: Learning curve with confidence interval
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        
        # Calculate moving average and standard deviation
        moving_std = np.array([np.std(rewards[max(0, i-window+1):i+1]) 
                              for i in range(len(rewards))])
        
        x = range(len(rewards))
        ax2.plot(x, rewards, alpha=0.3, label='Raw rewards')
        ax2.plot(x[window-1:], moving_avg, 'r-', linewidth=2, label=f'Moving average (window={window})')
        ax2.fill_between(x[window-1:], 
                        moving_avg - moving_std[window-1:], 
                        moving_avg + moving_std[window-1:], 
                        alpha=0.2, color='red', label='±1 std dev')
        
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Reward')
        ax2.set_title('Learning Curve with Confidence Interval')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def demo_trained_agent(self, num_demos: int = 3):
        """
        Demonstrate the trained agent's performance.
        """
        print("\n" + "=" * 70)
        print("DEMONSTRATING TRAINED AGENT")
        print("=" * 70)
        
        for demo in range(num_demos):
            sensors = self.sim.reset()
            state = self.agent.get_state_from_sensors(sensors)
            total_reward = 0
            
            print(f"\nDemo {demo + 1}:")
            print(f"Starting position: {self.sim.car_position:.2f}")
            print(f"Initial sensors: {sensors}")
            print("-" * 50)
            
            step = 0
            positions = []
            
            for step in range(self.max_steps):
                # Agent chooses best action (no exploration)
                action = self.agent.choose_action(state, training=False)
                
                # Take action
                sensors, reward, done = self.sim.step(action)
                next_state = self.agent.get_state_from_sensors(sensors)
                total_reward += reward
                
                # Store position for visualization
                positions.append(self.sim.car_position)
                
                # Display every 5th step
                if step % 5 == 0:
                    pattern = self.discretizer.get_sensor_pattern(state)
                    action_name = self.agent.action_names[action]
                    print(f"Step {step:3d}: State {state:2d} {pattern} → "
                          f"{action_name:12} → Reward: {reward:5.2f}")
                
                # Update state
                state = next_state
                
                if done:
                    print(f"Episode ended at step {step}")
                    break
            
            print(f"\nDemo {demo + 1} Summary:")
            print(f"  Total steps: {step + 1}")
            print(f"  Total reward: {total_reward:.2f}")
            print(f"  Final position: {self.sim.car_position:.2f}")
            
            # Plot car's path
            plt.figure(figsize=(10, 4))
            plt.plot(positions, 'b-', linewidth=2, marker='o', markersize=4)
            plt.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Line position')
            plt.xlabel('Time step')
            plt.ylabel('Car position')
            plt.title(f'Demo {demo + 1}: Car Position Over Time')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
            
            # Show sensor readings for this demo
            self.sim.visualize_episode(f"Demo {demo + 1}: Agent Performance")


def main():
    """Main training script."""
    
    # Create agent and simulator
    agent = QLearningAgent(
        learning_rate=config.LEARNING_RATE,
        discount_factor=config.DISCOUNT_FACTOR,
        exploration_rate=config.EXPLORATION_RATE
    )
    
    simulator = LineFollowingSimulator()
    
    # Create training manager
    trainer = TrainingManager(agent, simulator)
    
    # Train the agent
    trained_agent = trainer.train(
        num_episodes=config.EPISODES,
        render_interval=100  # Show details every 100 episodes
    )
    
    # Save the trained Q-table
    trained_agent.save_q_table('trained_q_table.npy')
    
    # Show training progress
    trainer.visualize_training_progress()
    
    # # Demonstrate trained agent
    # trainer.demo_trained_agent(num_demos=3)
    
    # Show final Q-table
    print("\nFinal Q-Table (Top 15 states):")
    trained_agent.print_q_table(top_n=15)
    
    ## Test agent performance
    # print("\n" + "=" * 70)
    # print("PERFORMANCE TEST")
    # print("=" * 70)
    # trained_agent.test_agent(simulator, num_episodes=5, max_steps=200)


if __name__ == "__main__":
    main()