"""
Quick training script for faster iteration.
Trains for fewer episodes to test if learning is working.
"""
from simulator import LineFollowingSimulator
from qlearning_agent import QLearningAgent
from train_qlearning import TrainingManager

def quick_train(episodes=200):
    """Quick training with fewer episodes for testing."""
    print("=" * 60)
    print("QUICK TRAINING TEST")
    print("=" * 60)
    
    # Create agent with higher learning rate for faster learning
    agent = QLearningAgent(
        learning_rate=0.2,      # Higher for faster learning
        discount_factor=0.9,
        exploration_rate=0.5,   # Higher exploration initially
    )
    
    simulator = LineFollowingSimulator()
    trainer = TrainingManager(agent, simulator)
    
    # Train for fewer episodes
    trainer.train(num_episodes=episodes, render_interval=20)
    
    # Quick test
    print("\nQuick test of learned policy:")
    test_episodes = 3
    
    for i in range(test_episodes):
        sensors = simulator.reset()
        state = agent.get_state_from_sensors(sensors)
        total_reward = 0
        
        for step in range(100):  # Shorter test
            action = agent.choose_action(state, training=False)
            sensors, reward, done = simulator.step(action)
            state = agent.get_state_from_sensors(sensors)
            total_reward += reward
            
            if done:
                break
        
        print(f"Test {i+1}: Steps={step+1}, Reward={total_reward:.2f}")
    
    # Save for later
    agent.save_q_table('quick_trained.npy')
    
    return agent

if __name__ == "__main__":
    quick_train(episodes=200)