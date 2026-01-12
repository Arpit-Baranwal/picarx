#!/usr/bin/env python3
"""
Hardware Adapter - Bridges simulation code to real Picar-X.
"""
from picarx import Picarx
import time
from typing import List, Tuple
import numpy as np
import readchar
        

class HardwareAdapter:
    """
    Adapts our simulation-based RL code to real Picar-X hardware.
    
    Key functions:
    1. Convert real sensor readings (0-4095) to simulation range (0-255)
    2. Convert simulation actions to real hardware commands
    3. Handle timing and safety for real hardware
    """
    
    def __init__(self):
        # Initialize Picar-X hardware
        self.px = Picarx()
        
        # YOUR ACTUAL CALIBRATION VALUES
        self.white_values = [1323, 1194, 1231]  # [L, M, R] on white
        self.black_values = [39, 34, 34]        # [L, M, R] on black
        self.thresholds = [681, 614, 633]       # Calculated thresholds
        
        # Normalize to simulation range (0-255)
        self.max_simulation_value = 255
        
        # Safety limits
        self.max_steering_angle = 30  # degrees
        self.max_speed = 50           # percent
        self.min_speed = 10           # percent
        
        # State tracking
        self.last_action = None
        self.consecutive_center_steps = 0
        
        print("Hardware Adapter Initialized")
        print(f"White calibration: {self.white_values}")
        print(f"Black calibration: {self.black_values}")
        print(f"Thresholds: {self.thresholds}")
    
    def normalize_sensor(self, raw_value: int, sensor_index: int) -> int:
        """
        Convert real sensor reading (0-4095) to simulation range (0-255).
        
        Formula: normalized = (raw - black) / (white - black) * 255
        """
        white = self.white_values[sensor_index]
        black = self.black_values[sensor_index]
        
        # Clip to calibration range
        clipped = max(black, min(white, raw_value))
        
        # Normalize to 0-255
        if white == black:  # Avoid division by zero
            return 128  # Middle value
        
        normalized = int(((clipped - black) / (white - black)) * self.max_simulation_value)
        
        # Ensure within 0-255 range
        return max(0, min(255, normalized))
    
    def get_sensors_normalized(self) -> List[int]:
        """
        Get real sensor readings and normalize to simulation range.
        """
        raw_sensors = self.px.get_grayscale_data()
        
        normalized = [
            self.normalize_sensor(raw_sensors[0], 0),  # Left
            self.normalize_sensor(raw_sensors[1], 1),  # Middle
            self.normalize_sensor(raw_sensors[2], 2),  # Right
        ]
        
        return normalized
    
    def get_sensors_raw(self) -> List[int]:
        """Get raw sensor readings (0-4095)."""
        return self.px.get_grayscale_data()
    
    def execute_action(self, action: int, speed: int = 30) -> None:
        """
        Execute a Q-learning action on real hardware.
        
        Actions: 0=Sharp left, 1=Slight left, 2=Straight, 
                 3=Slight right, 4=Sharp right
        """
        # Map actions to steering angles (based on your tests)
        angle_map = {
            0: -30,   # Sharp left
            1: -15,   # Slight left
            2: 0,     # Straight
            3: 15,    # Slight right
            4: 30     # Sharp right
        }
        
        # Get steering angle
        steering_angle = angle_map.get(action, 0)
        
        # Apply steering
        self.px.set_dir_servo_angle(steering_angle)
        
        # Apply speed (always forward for line following)
        self.px.forward(speed)
        
        # Small delay for action to take effect
        time.sleep(0.1)
        
        # Store last action
        self.last_action = action
        
        print(f"Action {action}: Steering={steering_angle}°, Speed={speed}%")
    
    def stop(self) -> None:
        """Stop the car safely."""
        self.px.stop()
        print("Car stopped")
    
    def test_normalization(self):
        """Test the sensor normalization."""
        print("\n" + "=" * 60)
        print("TESTING SENSOR NORMALIZATION")
        print("=" * 60)
        
        print("\n1. Test with BLACK line (should give LOW values ~0-50):")
        input("Place on BLACK line, press Enter...")
        
        for i in range(3):
            raw = self.get_sensors_raw()
            norm = self.get_sensors_normalized()
            print(f"  Raw: {raw} → Normalized: {norm}")
            time.sleep(0.5)
        
        print("\n2. Test with WHITE surface (should give HIGH values ~200-255):")
        input("Place on WHITE surface, press Enter...")
        
        for i in range(3):
            raw = self.get_sensors_raw()
            norm = self.get_sensors_normalized()
            print(f"  Raw: {raw} → Normalized: {norm}")
            time.sleep(0.5)
        
        print("\n3. Test with PARTIAL coverage:")
        input("Place half on black, half on white, press Enter...")
        
        for i in range(3):
            raw = self.get_sensors_raw()
            norm = self.get_sensors_normalized()
            print(f"  Raw: {raw} → Normalized: {norm}")
            time.sleep(0.5)
    
    def test_actions(self):
        """Test action execution (car elevated!)."""
        print("\n" + "=" * 60)
        print("TESTING ACTIONS (CAR MUST BE ELEVATED!)")
        print("=" * 60)
        
        response = input("Is the car SAFELY elevated? (yes/no): ").lower()
        if response != 'yes':
            print("Aborting action test for safety.")
            return
        
        print("\nTesting all 5 actions with 20% speed...")
        
        for action in range(5):
            print(f"\nAction {action}:")
            self.execute_action(action, speed=20)
            time.sleep(1)
            self.stop()
            time.sleep(0.5)
        
        print("\n✓ Action test complete")
        self.px.set_dir_servo_angle(0)  # Center steering
    
    def manual_drive_test(self):
        """Manual drive test to understand car behavior."""
        print("\n" + "=" * 60)
        print("MANUAL DRIVE TEST (FOR UNDERSTANDING)")
        print("=" * 60)
        
        response = input("Is the car on a TEST TRACK? (yes/no): ").lower()
        if response != 'yes':
            print("Please create a test track with black electrical tape on white surface.")
            print("Then run this test again.")
            return
        
        print("\nCommands:")
        print("  a = Sharp left")
        print("  s = Slight left")
        print("  d = Straight")
        print("  f = Slight right")
        print("  g = Sharp right")
        print("  space = Stop")
        print("  q = Quit")
        print("\nStart driving! (Use LOW speed ~20%)")
        

        while True:
            # Show current sensors
            raw = self.get_sensors_raw()
            norm = self.get_sensors_normalized()
            print(f"\nRaw sensors: {raw}")
            print(f"Normalized: {norm}")
            
            # Get command
            key = readchar.readkey().lower()
            
            if key == 'q':
                self.stop()
                break
            elif key == ' ':
                self.stop()
            elif key == 'a':
                self.execute_action(0, speed=20)  # Sharp left
            elif key == 's':
                self.execute_action(1, speed=20)  # Slight left
            elif key == 'd':
                self.execute_action(2, speed=20)  # Straight
            elif key == 'f':
                self.execute_action(3, speed=20)  # Slight right
            elif key == 'g':
                self.execute_action(4, speed=20)  # Sharp right
            else:
                print(f"Unknown key: {key}")
            
            time.sleep(0.1)


def main():
    """Main hardware adapter test."""
    print("PICAR-X HARDWARE ADAPTER")
    print("=" * 60)
    
    # Create adapter
    adapter = HardwareAdapter()
    
    # Test sensor normalization
    adapter.test_normalization()
    
    # Ask before proceeding to action tests
    print("\n" + "=" * 60)
    proceed = input("Ready to test ACTIONS? (car must be ELEVATED!) (yes/no): ").lower()
    
    if proceed == 'yes':
        adapter.test_actions()
    
    # Ask before manual drive
    print("\n" + "=" * 60)
    proceed = input("Ready for MANUAL DRIVE test? (needs test track) (yes/no): ").lower()
    
    if proceed == 'yes':
        adapter.manual_drive_test()
    
    print("\n" + "=" * 60)
    print("STEP 2 COMPLETE!")
    print("=" * 60)
    print("\nWhat we've accomplished:")
    print("1. Created normalization from real sensors (0-4095) to simulation range (0-255)")
    print("2. Created action mapping from Q-learning actions to real hardware")
    print("3. Tested that the conversion works correctly")

if __name__ == "__main__":
    main()