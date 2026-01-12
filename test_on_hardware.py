#!/usr/bin/env python3
"""
Step 3: Test trained Q-learning agent on real hardware with SAFETY FIRST.
"""
import numpy as np
import time
import signal
import sys
from hardware_adapter import HardwareAdapter
from qlearning_agent import QLearningAgent

class SafeRLTester:
    """
    Safely tests RL agent on real hardware with multiple safety layers.
    """
    
    def __init__(self):
        # Initialize hardware adapter
        self.adapter = HardwareAdapter()
        
        # Initialize RL agent
        self.agent = QLearningAgent()
        
        # Load the trained Q-table
        try:
            self.agent.load_q_table('quick_trained.npy')  # From your quick training
            print("✓ Loaded trained Q-table from 'quick_trained.npy'")
        except FileNotFoundError:
            print("⚠️  WARNING: quick_trained.npy not found!")
            print("   Using untrained agent (random actions)")
        
        # Safety parameters
        self.max_test_steps = 20
        self.safe_speed = 25  # Percent - START SLOW!
        self.emergency_stop = False
        
        # Setup emergency signal handler
        signal.signal(signal.SIGINT, self.emergency_stop_handler)
        
        # Statistics
        self.stats = {
            'steps': 0,
            'rewards': [],
            'states_visited': set()
        }
        
        print("\n" + "=" * 70)
        print("SAFETY-CONSCIOUS RL TESTER")
        print("=" * 70)
        print("SAFETY FEATURES:")
        print("1. Emergency stop: Press Ctrl+C at any time")
        print("2. Speed limited to 25% (slow and safe)")
        print("3. Manual override available")
        print("4. Step-by-step verification")
        print("=" * 70)
    
    def emergency_stop_handler(self, signum, frame):
        """Emergency stop when Ctrl+C is pressed."""
        print("\n⛔ EMERGENCY STOP ACTIVATED!")
        self.emergency_stop = True
        self.adapter.stop()
        sys.exit(0)
    
    def verify_sensors_before_start(self) -> bool:
        """Verify sensors are working before starting autonomous mode."""
        print("\n" + "=" * 60)
        print("PRE-FLIGHT SENSOR CHECK")
        print("=" * 60)
        
        print("Please position the car:")
        print("1. All sensors on WHITE surface")
        input("   Press Enter when ready...")
        
        sensors = self.adapter.get_sensors_normalized()
        print(f"   Readings: {sensors}")
        
        if not all(s > 200 for s in sensors):
            print("⚠️  WARNING: Not all sensors see white!")
            print("   Expected: all > 200, Got: {sensors}")
            response = input("   Continue anyway? (yes/no): ").lower()
            if response != 'yes':
                return False
        
        print("\n2. Middle sensor on BLACK line")
        input("   Press Enter when ready...")
        
        sensors = self.adapter.get_sensors_normalized()
        print(f"   Readings: {sensors}")
        
        if sensors[1] > 50:  # Middle sensor should be low on black
            print("⚠️  WARNING: Middle sensor not on black line!")
            print(f"   Expected: middle < 50, Got: {sensors[1]}")
            response = input("   Continue anyway? (yes/no): ").lower()
            if response != 'yes':
                return False
        
        print("\n✓ Pre-flight check passed!")
        return True
    
    def single_step_test(self):
        """Test ONE STEP at a time with manual verification."""
        print("\n" + "=" * 60)
        print("SINGLE-STEP VERIFICATION TEST")
        print("=" * 60)
        print("We'll run ONE step at a time so you can verify everything.")
        
        # Get initial state
        sensors = self.adapter.get_sensors_normalized()
        state = self.agent.get_state_from_sensors(sensors)
        pattern = self.agent.discretizer.get_sensor_pattern(state)
        
        print(f"\nInitial state:")
        print(f"  Raw sensors: {self.adapter.get_sensors_raw()}")
        print(f"  Normalized: {sensors}")
        print(f"  State: {state} {pattern}")
        
        step_count = 0
        
        while step_count < 10:  # Only 10 steps for safety
            print(f"\n--- Step {step_count + 1} ---")
            
            # Show current situation
            sensors = self.adapter.get_sensors_normalized()
            state = self.agent.get_state_from_sensors(sensors)
            pattern = self.agent.discretizer.get_sensor_pattern(state)
            
            print(f"Current: State {state} {pattern}, Sensors: {sensors}")
            
            # Ask agent for action
            action = self.agent.choose_action(state, training=False)
            action_name = self.agent.action_names[action]
            
            print(f"Agent wants: Action {action} ({action_name})")
            
            # Manual verification
            response = input("Execute this action? (y=yes, n=no, s=skip, q=quit): ").lower()
            
            if response == 'q':
                print("Test aborted by user.")
                break
            elif response == 's':
                print("Skipping this step...")
                step_count += 1
                continue
            elif response != 'y':
                print("Action cancelled.")
                continue
            
            # Execute action
            print(f"Executing: {action_name} at {self.safe_speed}% speed")
            self.adapter.execute_action(action, self.safe_speed)
            
            # Wait and get new state
            time.sleep(0.3)  # Let action complete
            self.adapter.stop()  # Stop after each step for safety
            
            new_sensors = self.adapter.get_sensors_normalized()
            new_state = self.agent.get_state_from_sensors(new_sensors)
            new_pattern = self.agent.discretizer.get_sensor_pattern(new_state)
            
            print(f"Result: New State {new_state} {new_pattern}, Sensors: {new_sensors}")
            
            step_count += 1
        
        print("\n✓ Single-step test complete!")
    
    def short_autonomous_test(self, max_steps: int = 50):
        """Short autonomous test with safety monitoring."""
        print("\n" + "=" * 60)
        print("SHORT AUTONOMOUS TEST (MAX {} STEPS)".format(max_steps))
        print("=" * 60)
        print("WARNING: Car will drive autonomously!")
        print("Keep hands ready to pick up the car if needed.")
        
        response = input("\nProceed with autonomous test? (yes/no): ").lower()
        if response != 'yes':
            print("Autonomous test cancelled.")
            return
        
        print("\nStarting in 3 seconds...")
        for i in range(3, 0, -1):
            print(f"{i}...")
            time.sleep(1)
        
        print("GO!")
        
        # Reset statistics
        self.stats = {'steps': 0, 'rewards': [], 'states_visited': set()}
        
        # Get initial state
        sensors = self.adapter.get_sensors_normalized()
        state = self.agent.get_state_from_sensors(sensors)
        
        for step in range(max_steps):
            if self.emergency_stop:
                print("⛔ Emergency stop triggered!")
                break
            
            # Get action from agent
            action = self.agent.choose_action(state, training=False)
            
            # Execute action
            self.adapter.execute_action(action, self.safe_speed)
            
            # Wait for action to take effect
            time.sleep(0.1)
            
            # Get new state
            new_sensors = self.adapter.get_sensors_normalized()
            new_state = self.agent.get_state_from_sensors(new_sensors)
            
            # Calculate simple reward for monitoring
            reward = self.calculate_simple_reward(new_sensors)
            
            # Update statistics
            self.stats['steps'] += 1
            self.stats['rewards'].append(reward)
            self.stats['states_visited'].add(new_state)
            
            # Display progress every 5 steps
            if step % 5 == 0:
                pattern = self.agent.discretizer.get_sensor_pattern(new_state)
                action_name = self.agent.action_names[action]
                print(f"Step {step:3d}: State {new_state:2d} {pattern} → {action_name:12} → Reward: {reward:5.2f}")
            
            # Update state
            state = new_state
            
            # Check if we should stop (all sensors white = lost line)
            if all(s > 200 for s in new_sensors):
                print(f"\n⚠️  Line lost at step {step}! Stopping.")
                break
        
        # Stop the car
        self.adapter.stop()
        
        # Print statistics
        self.print_test_statistics()
    
    def calculate_simple_reward(self, sensors):
        """Simple reward calculation for monitoring."""
        # Simplified version of our training reward
        middle = sensors[1]
        
        if middle < 50:  # On line
            return 1.0
        elif middle < 150:  # Transition
            return 0.2
        else:  # Off line
            return -1.0
    
    def print_test_statistics(self):
        """Print test results."""
        print("\n" + "=" * 60)
        print("TEST STATISTICS")
        print("=" * 60)
        
        if self.stats['steps'] == 0:
            print("No steps completed.")
            return
        
        print(f"Total steps: {self.stats['steps']}")
        print(f"Total reward: {sum(self.stats['rewards']):.2f}")
        print(f"Average reward per step: {np.mean(self.stats['rewards']):.2f}")
        print(f"Unique states visited: {len(self.stats['states_visited'])}")
        
        # Show most common actions
        print("\nPerformance summary:")
        avg_reward = np.mean(self.stats['rewards'])
        if avg_reward > 0.5:
            print("✅ EXCELLENT: Agent is following line well!")
        elif avg_reward > 0:
            print("⚠️  OK: Agent is somewhat following line")
        else:
            print("❌ POOR: Agent is losing the line")
    
    def analyze_q_table_for_hardware(self):
        """Analyze what the Q-table learned for hardware deployment."""
        print("\n" + "=" * 60)
        print("Q-TABLE ANALYSIS FOR HARDWARE")
        print("=" * 60)
        
        # Show top states by Q-value
        print("\nTop 10 states by maximum Q-value:")
        print("-" * 60)
        
        max_q_values = np.max(self.agent.q_table, axis=1)
        top_states = np.argsort(max_q_values)[-10:][::-1]
        
        for state in top_states:
            max_q = max_q_values[state]
            best_action = np.argmax(self.agent.q_table[state])
            pattern = self.agent.discretizer.get_sensor_pattern(state)
            action_name = self.agent.action_names[best_action]
            
            print(f"State {state:2d} {pattern}: Max Q={max_q:6.3f}, Best action: {action_name}")
        
        # Analyze common patterns
        print("\nCommon sensor patterns and learned actions:")
        print("-" * 60)
        
        common_patterns = [
            (0, 0, 0),  # All on line (centered)
            (2, 0, 0),  # Far right
            (0, 0, 2),  # Far left
            (0, 1, 2),  # Approaching from left
            (2, 1, 0),  # Approaching from right
        ]
        
        for pattern in common_patterns:
            if pattern in self.agent.discretizer.state_map:
                state = self.agent.discretizer.state_map[pattern]
                best_action = np.argmax(self.agent.q_table[state])
                action_name = self.agent.action_names[best_action]
                print(f"Pattern {pattern}: Best action = {action_name}")


def main():
    """Main testing script."""
    print("STEP 3: TEST TRAINED RL AGENT ON HARDWARE")
    print("=" * 70)
    
    # Create safe tester
    tester = SafeRLTester()
    
    # Menu for different tests
    while True:
        print("\n" + "=" * 60)
        print("MAIN MENU - SAFETY FIRST!")
        print("=" * 60)
        print("1. Pre-flight sensor check")
        print("2. Single-step verification test (SAFEST)")
        print("3. Short autonomous test (50 steps max)")
        print("4. Analyze Q-table for hardware")
        print("5. Emergency stop practice")
        print("6. Exit")
        
        choice = input("\nChoose option (1-6): ").strip()
        
        if choice == '1':
            if tester.verify_sensors_before_start():
                print("✓ Ready for testing!")
            else:
                print("✗ Pre-flight check failed")
        
        elif choice == '2':
            tester.single_step_test()
        
        elif choice == '3':
            tester.short_autonomous_test(max_steps=50)
        
        elif choice == '4':
            tester.analyze_q_table_for_hardware()
        
        elif choice == '5':
            print("\nEmergency stop practice:")
            print("Press Ctrl+C now to trigger emergency stop...")
            input("Press Enter when ready to try (will exit program)...")
        
        elif choice == '6':
            print("\nExiting. Remember to turn off Picar-X power!")
            break
        
        else:
            print("Invalid choice. Please enter 1-6.")


if __name__ == "__main__":
    main()