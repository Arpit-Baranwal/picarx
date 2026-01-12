import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

class LineFollowingSimulator:
    """
    A simplified 1D simulator for line following.
    The car can only move left/right relative to a black line.
    """
    
    def __init__(self):
        # Car properties
        self.car_position = 0.0  # 0 = perfectly centered on line
        self.line_position = 0.0  # Line is always at position 0
        
        # Simulation parameters
        self.max_position = 10.0  # Maximum off-center position
        self.drift_factor = 0.05  # Random environmental drift
        self.action_strength = 0.5  # How much actions move the car
        
        # Track history for visualization
        self.position_history = []
        self.sensor_history = []
        
    def reset(self) -> List[int]:
        """
        Reset the simulator to starting position.
        Returns: Initial sensor readings [IR_left, IR_middle, IR_right]
        """
        # Start slightly off-center (more realistic)
        self.car_position = np.random.uniform(-2.0, 2.0)
        self.position_history = [self.car_position]
        
        # Get initial sensor readings
        sensors = self._simulate_sensors()
        self.sensor_history = [sensors]
        
        return sensors
    
    def _simulate_sensors(self) -> List[int]:
        """
        Simulate IR sensor readings based on car position.
        Returns: [IR_left_value, IR_middle_value, IR_right_value]
        """
        # Calculate how far from center
        distance_from_line = abs(self.car_position)
        
        # Base sensor response (closer to line = lower values)
        if distance_from_line < 1.0:  # Very close to line
            base_value = 20
        elif distance_from_line < 3.0:  # Moderately close
            base_value = 20 + distance_from_line * 10
        else:  # Far from line
            base_value = 150 + distance_from_line * 5
            
        # Add Gaussian noise (real sensors have noise)
        noise = np.random.normal(0, 8)  # Mean 0, std dev 8
        
        # Position-dependent sensor values
        if self.car_position < -0.5:  # Car is LEFT of line
            # Left sensor sees line, middle sees some, right sees white
            ir_left = max(0, min(255, 30 + noise))
            ir_middle = max(0, min(255, base_value + noise*0.5))
            ir_right = max(0, min(255, 180 + noise))
            
        elif self.car_position > 0.5:  # Car is RIGHT of line
            # Right sensor sees line, middle sees some, left sees white
            ir_left = max(0, min(255, 180 + noise))
            ir_middle = max(0, min(255, base_value + noise*0.5))
            ir_right = max(0, min(255, 30 + noise))
            
        else:  # Car is CENTERED on line
            # Middle sensor sees line, sides see some
            ir_left = max(0, min(255, base_value + 20 + noise))
            ir_middle = max(0, min(255, 25 + noise))
            ir_right = max(0, min(255, base_value + 20 + noise))
            
        return [int(ir_left), int(ir_middle), int(ir_right)]
    
    def step(self, action: int) -> Tuple[List[int], float, bool]:
        """
        Execute an action and return new state, reward, and done flag.
        
        Args:
            action: 0=Sharp left, 1=Slight left, 2=Straight, 
                    3=Slight right, 4=Sharp right
        
        Returns:
            (new_sensors, reward, done)
        """
        # Execute the action
        if action == 0:  # Sharp left
            self.car_position -= self.action_strength * 2
        elif action == 1:  # Slight left
            self.car_position -= self.action_strength
        elif action == 2:  # Straight
            # Small random drift
            self.car_position += np.random.normal(0, 0.1)
        elif action == 3:  # Slight right
            self.car_position += self.action_strength
        elif action == 4:  # Sharp right
            self.car_position += self.action_strength * 2
        else:
            raise ValueError(f"Invalid action: {action}")
        
        # Add environmental drift (wind, uneven surface)
        self.car_position += np.random.normal(0, self.drift_factor)
        
        # Keep within bounds
        self.car_position = np.clip(
            self.car_position, 
            -self.max_position, 
            self.max_position
        )
        
        # Get new sensor readings
        new_sensors = self._simulate_sensors()
        
        # Store history for visualization
        self.position_history.append(self.car_position)
        self.sensor_history.append(new_sensors)
        
        # Calculate reward (simple version for now)
        reward = self._calculate_reward(new_sensors)
        
        # Check if episode is done
        done = self._check_done(new_sensors)
        
        return new_sensors, reward, done
    
    def _calculate_reward(self, sensors: List[int]) -> float:
        """
        Simple reward function based on middle sensor.
        We'll improve this later.
        """
        _, middle, _ = sensors
        
        if middle < 50:  # Middle sensor on black line
            return 1.0
        elif middle < 100:  # Middle sensor partially on line
            return 0.2
        else:  # Middle sensor completely off line
            return -1.0
    
    def _check_done(self, sensors: List[int]) -> bool:
        """
        Check if episode should end.
        """
        left, middle, right = sensors
        
        # Episode ends if all sensors see white (completely lost)
        if left > 180 and middle > 180 and right > 180:
            return True
        
        # Episode ends if too far off center
        if abs(self.car_position) > self.max_position * 0.8:
            return True
        
        return False
    
    def visualize_episode(self, title: str = "Episode Visualization"):
        """
        Create a visualization of the car's path and sensor readings.
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # Plot 1: Car position over time
        ax1.plot(self.position_history, 'b-', linewidth=2)
        ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Line position')
        ax1.set_xlabel('Time step')
        ax1.set_ylabel('Car position')
        ax1.set_title(f'{title} - Car Position')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Sensor readings over time
        sensor_data = np.array(self.sensor_history)
        ax2.plot(sensor_data[:, 0], 'r-', label='IR Left', alpha=0.7)
        ax2.plot(sensor_data[:, 1], 'g-', label='IR Middle', alpha=0.7)
        ax2.plot(sensor_data[:, 2], 'b-', label='IR Right', alpha=0.7)
        ax2.axhline(y=50, color='k', linestyle=':', alpha=0.5, label='Line threshold (50)')
        ax2.set_xlabel('Time step')
        ax2.set_ylabel('Sensor value')
        ax2.set_title('IR Sensor Readings')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def get_sensor_interpretation(self, sensors: List[int]) -> str:
        """
        Convert sensor readings to human-readable description.
        """
        left, middle, right = sensors
        
        if middle < 50:
            if left < 50 and right < 50:
                return "Perfectly centered on wide line"
            elif left < 50:
                return "Centered, drifting left"
            elif right < 50:
                return "Centered, drifting right"
            else:
                return "Perfectly centered on line"
        elif left < 50:
            return "Left of line"
        elif right < 50:
            return "Right of line"
        else:
            return "Lost line - all sensors white"


# Test the simulator
if __name__ == "__main__":
    print("Testing Line Following Simulator...")
    print("=" * 50)
    
    # Create simulator
    sim = LineFollowingSimulator()
    
    # Reset to starting position
    sensors = sim.reset()
    print(f"Initial sensors: {sensors}")
    print(f"Interpretation: {sim.get_sensor_interpretation(sensors)}")
    print()
    
    # # Test a few manual steps
    # print("Testing manual control sequence: Straight → Slight right → Sharp left")
    
    # actions = [2, 3, 0]  # Straight, Slight right, Sharp left
    # for i, action in enumerate(actions):
    #     sensors, reward, done = sim.step(action)
    #     print(f"Step {i+1}: Action={action}, Sensors={sensors}, Reward={reward:.2f}, Done={done}")
    #     print(f"  Position: {sim.car_position:.2f}, Interpretation: {sim.get_sensor_interpretation(sensors)}")
    
    # print()
    # print("Episode statistics:")
    # print(f"  Final position: {sim.car_position:.2f}")
    # print(f"  Total steps: {len(sim.position_history)}")
    # print(f"  Average middle sensor value: {np.mean([s[1] for s in sim.sensor_history]):.1f}")
    
    # Ask if user wants to see visualization
    response = input("\nShow visualization? (y/n): ")
    if response.lower() == 'y':
        sim.visualize_episode("Manual Control Test")