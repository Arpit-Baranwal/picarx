"""
Monitor training progress in real-time.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from train_qlearning import TrainingManager
from qlearning_agent import QLearningAgent
from simulator import LineFollowingSimulator

class TrainingMonitor:
    """Real-time training monitor."""
    
    def __init__(self, trainer: TrainingManager):
        self.trainer = trainer
        self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 8))
        self.setup_plots()
        
    def setup_plots(self):
        """Initialize empty plots."""
        self.axes[0, 0].set_title('Reward per Episode')
        self.axes[0, 0].set_xlabel('Episode')
        self.axes[0, 0].set_ylabel('Reward')
        self.axes[0, 0].grid(True, alpha=0.3)
        self.reward_line, = self.axes[0, 0].plot([], [], 'b-')
        
        self.axes[0, 1].set_title('Episode Length')
        self.axes[0, 1].set_xlabel('Episode')
        self.axes[0, 1].set_ylabel('Steps')
        self.axes[0, 1].grid(True, alpha=0.3)
        self.length_line, = self.axes[0, 1].plot([], [], 'g-')
        
        self.axes[1, 0].set_title('Exploration Rate')
        self.axes[1, 0].set_xlabel('Episode')
        self.axes[1, 0].set_ylabel('ε')
        self.axes[1, 0].grid(True, alpha=0.3)
        self.exploration_line, = self.axes[1, 0].plot([], [], 'r-')
        
        self.axes[1, 1].set_title('Q-Table Heatmap')
        self.heatmap = self.axes[1, 1].imshow(np.zeros((27, 5)), 
                                              aspect='auto', 
                                              cmap='hot', 
                                              vmin=-1, vmax=1)
        plt.colorbar(self.heatmap, ax=self.axes[1, 1], label='Q-Value')
        
        plt.tight_layout()
        
    def update_plots(self, frame):
        """Update plots with latest data."""
        rewards = self.trainer.agent.training_history['episode_rewards']
        lengths = self.trainer.agent.training_history['episode_lengths']
        exploration = self.trainer.agent.training_history['exploration_rates']
        
        if len(rewards) > 0:
            x = range(len(rewards))
            
            # Update reward plot
            self.reward_line.set_data(x, rewards)
            self.axes[0, 0].relim()
            self.axes[0, 0].autoscale_view()
            
            # Update length plot
            self.length_line.set_data(x, lengths)
            self.axes[0, 1].relim()
            self.axes[0, 1].autoscale_view()
            
            # Update exploration plot
            self.exploration_line.set_data(x, exploration)
            self.axes[1, 0].relim()
            self.axes[1, 0].autoscale_view()
            
            # Update heatmap
            self.heatmap.set_data(self.trainer.agent.q_table.T)
            self.heatmap.autoscale()
            
        return [self.reward_line, self.length_line, self.exploration_line, self.heatmap]

def monitor_live_training(episodes=500):
    """Run training with live monitoring."""
    agent = QLearningAgent()
    simulator = LineFollowingSimulator()
    trainer = TrainingManager(agent, simulator)
    
    monitor = TrainingMonitor(trainer)
    
    # Set up animation
    ani = FuncAnimation(monitor.fig, monitor.update_plots, 
                       interval=1000,  # Update every second
                       blit=False)
    
    # Start training in a way that allows monitoring
    print("Starting training with live monitoring...")
    print("Close plot window to stop training.")
    
    plt.show(block=False)
    
    # Train while monitoring
    for episode in range(episodes):
        episode_reward, episode_length = trainer.run_episode(episode)
        
        trainer.agent.training_history['episode_rewards'].append(episode_reward)
        trainer.agent.training_history['episode_lengths'].append(episode_length)
        trainer.agent.training_history['exploration_rates'].append(
            trainer.agent.exploration_rate
        )
        
        if episode % 10 == 0:
            print(f"Episode {episode + 1:4d}: "
                  f"Reward = {episode_reward:7.2f}, "
                  f"Steps = {episode_length:3d}, "
                  f"ε = {trainer.agent.exploration_rate:.3f}")
        
        if episode % 5 == 0:
            monitor.fig.canvas.draw_idle()
            monitor.fig.canvas.flush_events()
    
    print("\nTraining complete!")
    return trainer.agent

if __name__ == "__main__":
    # Quick test of monitoring
    print("Testing live monitoring (will run 100 episodes)...")
    trained_agent = monitor_live_training(episodes=100)
    trained_agent.save_q_table('monitored_training.npy')