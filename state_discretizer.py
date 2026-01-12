import numpy as np
from typing import List, Tuple

class StateDiscretizer:
    """
    Converts continuous sensor readings (0-255) into discrete states for Q-Learning.
    
    We'll use 3 levels per sensor:
    0: LOW    (0-50)   = On black line
    1: MEDIUM (51-150) = Transition area  
    2: HIGH   (151-255) = On white surface
    
    Total states: 3 × 3 × 3 = 27 possible restates
    """
    
    # Sensor thresholds
    LOW_THRESHOLD = 50    # Below this = on line
    HIGH_THRESHOLD = 150  # Above this = on white
    
    def __init__(self):
        # We have 3 sensors, each with 3 possible levels
        self.num_sensors = 3
        self.levels_per_sensor = 3
        self.total_states = self.levels_per_sensor ** self.num_sensors  # 27
        
        # mapping from (L,M,R) tuple to state index
        self.state_map = {}
        self._create_state_mapping()
        
        # For debugging: Create reverse mapping (state index → sensor pattern)
        self.reverse_map = {v: k for k, v in self.state_map.items()}
    
    def _create_state_mapping(self):
        """mapping from (L,M,R) tuple to state index (0-26)"""
        index = 0
        for left in range(3):      # 0, 1, 2
            for middle in range(3):  # 0, 1, 2
                for right in range(3): # 0, 1, 2
                    self.state_map[(left, middle, right)] = index
                    index += 1
    
    def discretize_sensor(self, value: int) -> int:
        """
        Convert single sensor reading to discrete level.
        0: LOW (on line), 1: MEDIUM, 2: HIGH (on white)
        """
        if value <= self.LOW_THRESHOLD:
            return 0  # On black line
        elif value <= self.HIGH_THRESHOLD:
            return 1  # Transition area
        else:
            return 2  # On white surface
    
    def discretize_state(self, sensors: List[int]) -> int:
        """
        Convert continuous sensor readings [L,M,R] to state index (0-26).
        """
        # Discretize each sensor
        discrete_sensors = tuple(self.discretize_sensor(s) for s in sensors)
        
        # Look up state index
        return self.state_map[discrete_sensors]
    
    def get_sensor_pattern(self, state_index: int) -> Tuple[int, int, int]:
        """
        Convert state index back to sensor pattern (L,M,R).
        Useful for debugging.
        """
        return self.reverse_map[state_index]
    
    def get_human_readable_state(self, sensors: List[int]) -> str:
        """
        Convert sensors to human-readable description.
        """
        discrete = [self.discretize_sensor(s) for s in sensors]
        L, M, R = discrete
        
        # Common patterns and their meanings
        patterns = {
            (0, 0, 0): "Perfectly centered on wide line",
            (0, 0, 1): "Centered, slightly right of line",
            (0, 0, 2): "Far left of line",
            (1, 0, 0): "Centered, slightly left of line",
            (2, 0, 0): "Far right of line",
            (0, 1, 2): "Approaching from left",
            (2, 1, 0): "Approaching from right",
            (2, 2, 2): "Completely lost (all white)",
        }
        
        pattern = tuple(discrete)
        if pattern in patterns:
            return patterns[pattern]
        else:
            return f"Pattern: {pattern}"
    
    def print_all_states(self):
        """Print all 27 possible states for reference."""
        print("All 27 Possible States:")
        print("=" * 60)
        print("Index | Pattern | Description")
        print("-" * 60)
        
        for index in range(self.total_states):
            pattern = self.get_sensor_pattern(index)
            desc = self.get_human_readable_state([p * 100 for p in pattern])  # Fake values
            print(f"{index:5d} | {pattern}     | {desc}")
    
    def test_discretization(self):
        """Test the discretization with example sensor readings."""
        test_cases = [
            ([25, 30, 180], "Far left of line"),
            ([180, 30, 25], "Far right of line"),
            ([45, 20, 45], "Perfectly centered"),
            ([200, 200, 200], "Completely lost"),
            ([60, 40, 190], "Centered, drifting right"),
        ]
        
        print("Testing Discretization:")
        print("=" * 60)
        for sensors, expected_desc in test_cases:
            state = self.discretize_state(sensors)
            pattern = self.get_sensor_pattern(state)
            desc = self.get_human_readable_state(sensors)
            
            print(f"Sensors: {sensors}")
            print(f"  → Discrete: {pattern} → State index: {state}")
            print(f"  → Description: {desc}")
            print(f"  → Expected: {expected_desc}")
            print("-" * 60)


# Quick test
if __name__ == "__main__":
    discretizer = StateDiscretizer()
    
    # Show all possible states
    discretizer.print_all_states()
    print("\n")
    
    # Test with examples
    discretizer.test_discretization()
    
    # Test with your actual sensor readings from earlier
    print("\nYour actual sensor readings from testing:")
    print("=" * 60)
    
    your_readings = [
        [174, 30, 24],   # Your Step 0
        [45, 30, 45],    # Your Step 1  
        [42, 27, 42],    # Your Step 2
    ]
    
    for i, sensors in enumerate(your_readings):
        state = discretizer.discretize_state(sensors)
        pattern = discretizer.get_sensor_pattern(state)
        desc = discretizer.get_human_readable_state(sensors)
        
        print(f"Step {i}: {sensors}")
        print(f"  → Pattern: {pattern} → State: {state}")
        print(f"  → Meaning: {desc}")
        print()