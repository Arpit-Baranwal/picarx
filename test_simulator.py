from simulator import LineFollowingSimulator
import config

def test_different_starting_positions():
    """Test how sensors respond from different starting positions."""
    sim = LineFollowingSimulator()
    
    print("Testing different starting positions:")
    print("-" * 40)
    
    test_positions = [-4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 4.0]
    
    for pos in test_positions:
        sim.car_position = pos
        sensors = sim._simulate_sensors()
        interpretation = sim.get_sensor_interpretation(sensors)
        
        print(f"Position: {pos:5.1f} | Sensors: {sensors} | {interpretation}")

def test_action_effects():
    """Test how each action affects the car position."""
    sim = LineFollowingSimulator()
    
    print("\nTesting action effects from center:")
    print("-" * 40)
    
    # Start from center
    sim.reset()
    
    actions = list(config.ACTIONS.keys())
    action_names = list(config.ACTIONS.values())
    
    for action, name in zip(actions, action_names):
        # Save starting position
        start_pos = sim.car_position
        
        # Take action
        sensors, reward, _ = sim.step(action)
        
        # Calculate change
        change = sim.car_position - start_pos
        
        print(f"{name:12} | Position change: {change:6.2f} | Sensors: {sensors}")

if __name__ == "__main__":
    test_different_starting_positions()
    test_action_effects()
    
    # Interactive test
    print("\n" + "="*50)
    print("Interactive test - try controlling the car!")
    print("Enter actions: 0=Sharp left, 1=Slight left, 2=Straight,")
    print("               3=Slight right, 4=Sharp right, q=Quit")
    
    sim = LineFollowingSimulator()
    sim.reset()
    
    step = 0
    while True:
        print(f"\nStep {step}: Position = {sim.car_position:.2f}")
        sensors = sim._simulate_sensors()
        print(f"Sensors: L={sensors[0]:3d}, M={sensors[1]:3d}, R={sensors[2]:3d}")
        print(f"Interpretation: {sim.get_sensor_interpretation(sensors)}")
        
        user_input = input("Action (0-4, q to quit): ").strip().lower()
        
        if user_input == 'q':
            break
        
        try:
            action = int(user_input)
            if 0 <= action <= 4:
                sensors, reward, done = sim.step(action)
                step += 1
                print(f"Reward: {reward:.2f}, Done: {done}")
                
                if done:
                    print("Episode ended!")
                    break
            else:
                print("Please enter 0-4 or q")
        except ValueError:
            print("Please enter 0-4 or q")
    
    print(f"\nFinal position: {sim.car_position:.2f}")
    print(f"Total steps: {step}")