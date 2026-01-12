"""
Exploring Picar-X hardware.
DO NOT RUN THE CAR YET - just read sensors and understand them.
"""
from picarx import Picarx
import time

def explore_sensors():
    """Explore how your IR sensors work in the real world."""
    print("=" * 60)
    print("STEP 1: EXPLORING PICAR-X SENSORS")
    print("=" * 60)
    
    px = Picarx()
    
    print("\n1. Testing IR Grayscale Sensors:")
    print("-" * 40)
    
    input("Place the car on a WHITE surface (paper/floor). Press Enter when ready...")
    
    white_readings = []
    for i in range(5):
        sensors = px.get_grayscale_data()
        white_readings.append(sensors)
        print(f"  Reading {i+1}: Left={sensors[0]:3d}, Middle={sensors[1]:3d}, Right={sensors[2]:3d}")
        time.sleep(0.5)
    
    avg_white = [sum(x)/len(x) for x in zip(*white_readings)]
    print(f"\n  Average on WHITE: Left={avg_white[0]:.0f}, Middle={avg_white[1]:.0f}, Right={avg_white[2]:.0f}")
    
    input("\nPlace the car on a BLACK line (electrical tape). Press Enter when ready...")
    
    black_readings = []
    for i in range(5):
        sensors = px.get_grayscale_data()
        black_readings.append(sensors)
        print(f"  Reading {i+1}: Left={sensors[0]:3d}, Middle={sensors[1]:3d}, Right={sensors[2]:3d}")
        time.sleep(0.5)
    
    avg_black = [sum(x)/len(x) for x in zip(*black_readings)]
    print(f"\n  Average on BLACK: Left={avg_black[0]:.0f}, Middle={avg_black[1]:.0f}, Right={avg_black[2]:.0f}")
    
    print("\n2. Calculating Sensor Thresholds:")
    print("-" * 40)
    
    threshold = [(w + b) / 2 for w, b in zip(avg_white, avg_black)]
    
    print(f"  Left sensor:   White={avg_white[0]:.0f}, Black={avg_black[0]:.0f}, Threshold≈{threshold[0]:.0f}")
    print(f"  Middle sensor: White={avg_white[1]:.0f}, Black={avg_black[1]:.0f}, Threshold≈{threshold[1]:.0f}")
    print(f"  Right sensor:  White={avg_white[2]:.0f}, Black={avg_black[2]:.0f}, Threshold≈{threshold[2]:.0f}")
    
    with open('sensor_calibration.txt', 'w') as f:
        f.write(f"White surface readings: {avg_white}\n")
        f.write(f"Black line readings: {avg_black}\n")
        f.write(f"Suggested thresholds: {threshold}\n")
    
    print("\n✓ Calibration data saved to 'sensor_calibration.txt'")
    
    return avg_white, avg_black, threshold

def explore_steering():
    """Explore steering servo limits."""
    print("\n3. Exploring Steering Servo:")
    print("-" * 40)
    print("WARNING: Wheels will move! Make sure car is ELEVATED or on stand.")
    
    response = input("Is the car SAFELY elevated? (yes/no): ").lower()
    if response != 'yes':
        print("Aborting steering test for safety.")
        return
    
    px = Picarx()
    
    print("\nTesting steering angles...")
    
    # Center the steering
    px.set_dir_servo_angle(0)
    print("  Set to 0° (center)")
    time.sleep(1)
    
    # Test left limits
    for angle in [-10, -20, -30]:
        px.set_dir_servo_angle(angle)
        print(f"  Set to {angle}° (left)")
        time.sleep(1)
    
    # Return to center
    px.set_dir_servo_angle(0)
    print("  Returned to 0°")
    time.sleep(1)
    
    # Test right limits
    for angle in [10, 20, 30]:
        px.set_dir_servo_angle(angle)
        print(f"  Set to {angle}° (right)")
        time.sleep(1)
    
    # Return to center and stop
    px.set_dir_servo_angle(0)
    px.stop()
    print("\n✓ Steering test complete")
    
    # Save steering limits
    with open('steering_calibration.txt', 'a') as f:
        f.write("\nSteering tested: -30° to 30° works\n")

def explore_motors():
    """Explore motor speed ranges."""
    print("\n4. Exploring Motor Speeds:")
    print("-" * 40)
    print("WARNING: Wheels will spin! Make sure car is ELEVATED.")
    
    response = input("Is the car SAFELY elevated? (yes/no): ").lower()
    if response != 'yes':
        print("Aborting motor test for safety.")
        return
    
    px = Picarx()
    
    print("\nTesting forward speeds (0-100%)...")
    
    # Test forward speeds
    for speed in [10, 20, 30, 40, 50]:
        px.forward(speed)
        print(f"  Forward at {speed}% power")
        time.sleep(1)
    
    px.stop()
    print("  Stopped")
    time.sleep(1)
    
    print("\nTesting backward speeds...")
    
    # Test backward speeds
    for speed in [10, 20, 30]:
        px.backward(speed)
        print(f"  Backward at {speed}% power")
        time.sleep(1)
    
    px.stop()
    print("\n✓ Motor test complete")
    
    # Save motor observations
    with open('motor_calibration.txt', 'w') as f:
        f.write("Motor test: 10-50% forward works, 10-30% backward works\n")

def main():
    """Main exploration script."""
    print("PICAR-X HARDWARE EXPLORATION")
    print("=" * 60)
    print("IMPORTANT SAFETY RULES:")
    print("1. Keep hands away from wheels during motor tests")
    print("2. Elevate the car during steering/motor tests")
    print("3. Have emergency stop ready (unplug battery if needed)")
    print("=" * 60)
    
    white_vals, black_vals, thresholds = explore_sensors()
    
    print("\n" + "=" * 60)
    proceed = input("Ready to proceed to STEERING tests? (yes/no): ").lower()
    
    if proceed == 'yes':
        explore_steering()
        
        print("\n" + "=" * 60)
        proceed = input("Ready to proceed to MOTOR tests? (yes/no): ").lower()
        
        if proceed == 'yes':
            explore_motors()
    
    print("\n" + "=" * 60)
    print("EXPLORATION COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Review calibration files created:")
    print("   - sensor_calibration.txt")
    print("   - steering_calibration.txt")
    print("   - motor_calibration.txt")
    print("2. We'll use these values to adapt our simulator to reality.")

if __name__ == "__main__":
    main()