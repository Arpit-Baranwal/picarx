from simulator import LineFollowingSimulator
from state_discretizer import StateDiscretizer
from qlearning_agent import QLearningAgent
import numpy as np
def test_state_mapping():
    """Test that sensor readings map to correct states."""
    print("Testing State Mapping with Simulator")
    print("=" * 60)
    
    sim = LineFollowingSimulator()
    discretizer = StateDiscretizer()
    
    # Test specific positions
    test_positions = [
        (-3.0, "Should be far left"),
        (-1.5, "Should be left of line"),
        (-0.3, "Should be centered"),
        (0.0, "Should be perfectly centered"),
        (0.3, "Should be centered"),
        (1.5, "Should be right of line"),
        (3.0, "Should be far right"),
    ]
    
    for pos, description in test_positions:
        sim.car_position = pos
        sensors = sim._simulate_sensors()
        state = discretizer.discretize_state(sensors)
        pattern = discretizer.get_sensor_pattern(state)
        human_desc = discretizer.get_human_readable_state(sensors)
        
        print(f"Position: {pos:5.1f} | Sensors: {sensors}")
        print(f"  → State: {state:2d} | Pattern: {pattern} | {human_desc}")
        print(f"  → Expected: {description}")
        print()

def test_manual_policy():
    """Test a simple manual policy to see if it makes sense."""
    print("\nTesting Manual Policy")
    print("=" * 60)
    
    sim = LineFollowingSimulator()
    discretizer = StateDiscretizer()
    
    # Simple manual policy: if left sensor sees line, go left, etc.
    def manual_policy(sensors):
        L, M, R = [discretizer.discretize_sensor(s) for s in sensors]
        
        if M == 0:  # Middle on line
            return 2  # Go straight
        elif L == 0:  # Left on line
            return 0  # Sharp left
        elif R == 0:  # Right on line
            return 4  # Sharp right
        elif L == 1:  # Left in transition
            return 1  # Slight left
        elif R == 1:  # Right in transition
            return 3  # Slight right
        else:  # All white or all high
            return 2  # Go straight and hope for the best
    
    # Test the policy
    sim.reset()
    print("Starting position:", sim.car_position)
    
    for step in range(10):
        sensors = sim._simulate_sensors()
        state = discretizer.discretize_state(sensors)
        action = manual_policy(sensors)
        
        print(f"Step {step}: State {state} | Sensors {sensors}")
        print(f"  → Action: {action}")
        
        # Take action
        sensors, reward, done = sim.step(action)
        print(f"  → Reward: {reward:.2f}, Done: {done}")
        
        if done:
            print("Episode ended!")
            break
        print()

def test_q_learning_update():
    """Test the Q-learning update formula."""
    print("\nTesting Q-Learning Update")
    print("=" * 60)
    
    agent = QLearningAgent()
    
    # Simulate a learning step
    state = 10
    action = 2  # Straight
    reward = 1.0
    next_state = 12
    
    print(f"Before update:")
    print(f"  Q({state}, {action}) = {agent.q_table[state, action]:.3f}")
    print(f"  Max Q in next state {next_state} = {np.max(agent.q_table[next_state]):.3f}")
    
    # Update
    agent.update_q_table(state, action, reward, next_state)
    
    print(f"\nAfter update:")
    print(f"  Q({state}, {action}) = {agent.q_table[state, action]:.3f}")
    
    # Formula breakdown
    print("\nUpdate calculation:")
    print(f"  Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]")
    print(f"  = 0 + 0.1 × [1.0 + 0.9 × 0 - 0]")
    print(f"  = 0.1")

if __name__ == "__main__":
    test_state_mapping()
    test_manual_policy()
    test_q_learning_update()