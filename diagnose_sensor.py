#!/usr/bin/env python3
"""
Step 3.5: Diagnose and fix sensor calibration issues.
"""
from picarx import Picarx
import time
import numpy as np

def diagnose_sensor_issue():
    """Diagnose why sensors don't read equally on black line."""
    print("=" * 70)
    print("SENSOR DIAGNOSIS TOOL")
    print("=" * 70)
    
    px = Picarx()
    
    print("\n1. Test ALL sensors on EXACT SAME black spot:")
    print("-" * 60)
    print("Find a uniform black area (electrical tape works best).")
    print("Position so ALL THREE sensors are over the SAME black spot.")
    
    input("Press Enter when all sensors are on same black spot...")
    
    readings = []
    for i in range(10):
        sensors = px.get_grayscale_data()
        readings.append(sensors)
        print(f"  Reading {i+1}: {sensors}")
        time.sleep(0.2)
    
    readings = np.array(readings)
    averages = np.mean(readings, axis=0)
    std_devs = np.std(readings, axis=0)
    
    print(f"\n  Averages: Left={averages[0]:.0f}, Middle={averages[1]:.0f}, Right={averages[2]:.0f}")
    print(f"  Std Devs: Left={std_devs[0]:.2f}, Middle={std_devs[1]:.2f}, Right={std_devs[2]:.2f}")
    
    # Check if they're similar
    max_diff = max(averages) - min(averages)
    print(f"\n  Maximum difference between sensors: {max_diff:.0f}")
    
    if max_diff > 100:
        print("  ⚠️  WARNING: Large difference between sensors!")
        print("     Sensors should read similarly on same surface.")
    else:
        print("  ✅ Sensors reading similarly.")
    
    print("\n2. Test individual sensors:")
    print("-" * 60)
    print("We'll test each sensor individually on black and white.")
    
    sensor_names = ['Left', 'Middle', 'Right']
    new_calibration = {'white': [], 'black': []}
    
    for i, name in enumerate(sensor_names):
        print(f"\n  Testing {name} sensor:")
        
        input(f"    Place ONLY {name} sensor on BLACK spot, press Enter...")
        black_readings = []
        for j in range(5):
            val = px.get_grayscale_data()[i]
            black_readings.append(val)
            print(f"    Reading: {val}")
            time.sleep(0.2)
        
        avg_black = np.mean(black_readings)
        
        input(f"    Place ONLY {name} sensor on WHITE spot, press Enter...")
        white_readings = []
        for j in range(5):
            val = px.get_grayscale_data()[i]
            white_readings.append(val)
            print(f"    Reading: {val}")
            time.sleep(0.2)
        
        avg_white = np.mean(white_readings)
        
        print(f"\n    {name} sensor:")
        print(f"      Black average: {avg_black:.0f}")
        print(f"      White average: {avg_white:.0f}")
        print(f"      Difference: {avg_white - avg_black:.0f}")
        
        new_calibration['black'].append(avg_black)
        new_calibration['white'].append(avg_white)
    
    print("\n3. Update calibration file:")
    print("-" * 60)
    
    print(f"New calibration values:")
    print(f"  White: {new_calibration['white']}")
    print(f"  Black: {new_calibration['black']}")
    
    # Calculate thresholds
    thresholds = [(w + b) / 2 for w, b in zip(new_calibration['white'], new_calibration['black'])]
    print(f"  Thresholds: {thresholds}")
    
    # Save new calibration
    with open('accurate_calibration.txt', 'w') as f:
        f.write(f"# Accurate per-sensor calibration\n")
        f.write(f"white_values = {new_calibration['white']}\n")
        f.write(f"black_values = {new_calibration['black']}\n")
        f.write(f"thresholds = {thresholds}\n")
    
    print(f"\n✓ New calibration saved to 'accurate_calibration.txt'")
    
    # Test normalization with new values
    print("\n4. Test normalization with new values:")
    print("-" * 60)
    
    # Test current black reading
    input("Place all sensors on black line, press Enter...")
    
    for i in range(3):
        raw = px.get_grayscale_data()
        normalized = []
        for j in range(3):
            white = new_calibration['white'][j]
            black = new_calibration['black'][j]
            
            # Normalize
            if white == black:
                norm = 128
            else:
                norm = int(((raw[j] - black) / (white - black)) * 255)
                norm = max(0, min(255, norm))
            
            normalized.append(norm)
        
        print(f"  Raw: {raw} → Normalized: {normalized}")
        time.sleep(0.5)
    
    return new_calibration

def test_discretization_with_new_calibration(calibration):
    """Test if discretization works correctly with new calibration."""
    print("\n" + "=" * 60)
    print("DISCRETIZATION TEST")
    print("=" * 60)
    
    px = Picarx()
    
    print("Testing discretization logic:")
    
    # Test on black
    print("\n1. On BLACK line (should give (0,0,0)):")
    input("Place on black line, press Enter...")
    
    raw = px.get_grayscale_data()
    print(f"  Raw: {raw}")
    
    # Manually discretize
    discretized = []
    for i in range(3):
        value = raw[i]
        black = calibration['black'][i]
        white = calibration['white'][i]
        threshold = (white + black) / 2
        
        if value < threshold * 0.8:  # Well below threshold
            discretized.append(0)  # LOW
        elif value > threshold * 1.2:  # Well above threshold
            discretized.append(2)  # HIGH
        else:
            discretized.append(1)  # MEDIUM
    
    print(f"  Discretized: {tuple(discretized)}")
    
    if discretized == [0, 0, 0]:
        print("  ✅ Perfect! All sensors see black as LOW")
    else:
        print(f"  ⚠️  Issue: Should be (0,0,0), got {tuple(discretized)}")
    
    # Test on white
    print("\n2. On WHITE surface (should give (2,2,2)):")
    input("Place on white surface, press Enter...")
    
    raw = px.get_grayscale_data()
    print(f"  Raw: {raw}")
    
    discretized = []
    for i in range(3):
        value = raw[i]
        black = calibration['black'][i]
        white = calibration['white'][i]
        threshold = (white + black) / 2
        
        if value < threshold * 0.8:
            discretized.append(0)
        elif value > threshold * 1.2:
            discretized.append(2)
        else:
            discretized.append(1)
    
    print(f"  Discretized: {tuple(discretized)}")
    
    if discretized == [2, 2, 2]:
        print("  ✅ Perfect! All sensors see white as HIGH")
    else:
        print(f"  ⚠️  Issue: Should be (2,2,2), got {tuple(discretized)}")

def create_adaptive_calibration():
    """Create calibration that adapts to sensor variations."""
    print("\n" + "=" * 60)
    print("ADAPTIVE CALIBRATION SOLUTION")
    print("=" * 60)
    
    print("\nSince sensors vary, let's create an adaptive approach:")
    print("1. Use RELATIVE differences instead of absolute values")
    print("2. Normalize based on MIN and MAX observed values")
    print("3. Use per-sensor thresholds")
    
    # Create adaptive calibration class
    adaptive_code = '''
class AdaptiveHardwareAdapter:
    """Adaptive hardware adapter that handles sensor variations."""
    
    def __init__(self):
        from picarx import Picarx
        self.px = Picarx()
        
        # Per-sensor calibration (from your diagnosis)
        self.white_values = [YOUR_WHITE_VALUES]  # Replace with actual
        self.black_values = [YOUR_BLACK_VALUES]  # Replace with actual
        
        # Adaptive thresholds (20% buffer zone)
        self.thresholds = []
        for i in range(3):
            threshold = (self.white_values[i] + self.black_values[i]) / 2
            self.thresholds.append(threshold)
    
    def adaptive_discretize(self, raw_sensors):
        """Adaptive discretization that handles sensor variations."""
        discrete = []
        
        for i in range(3):
            value = raw_sensors[i]
            threshold = self.thresholds[i]
            
            # Use wider margins for variability
            if value < threshold * 0.7:  # 30% below threshold = definitely black
                discrete.append(0)  # LOW
            elif value > threshold * 1.3:  # 30% above threshold = definitely white
                discrete.append(2)  # HIGH
            else:
                discrete.append(1)  # MEDIUM (transition)
        
        return discrete
    
    def get_state_adaptive(self):
        """Get state using adaptive discretization."""
        raw = self.px.get_grayscale_data()
        discrete = self.adaptive_discretize(raw)
        
        # Convert to state index (0-26)
        from state_discretizer import StateDiscretizer
        discretizer = StateDiscretizer()
        
        # We need to modify StateDiscretizer to accept our adaptive approach
        # Or create our own mapping
        
        return discrete
'''
    
    print("\nAdaptive calibration code prepared.")
    print("We'll implement this after diagnosis.")

def main():
    """Main diagnosis script."""
    print("STEP 3.5: DIAGNOSE SENSOR CALIBRATION ISSUES")
    print("=" * 70)
    
    print("\nYour issue: Sensors don't read equally on black line.")
    print("Left: 331 → 58 (MEDIUM)")
    print("Middle: 174 → 31 (LOW)")
    print("Right: 110 → 16 (LOW)")
    print("\nThis causes State (1,0,0) instead of (0,0,0)")
    
    # Run diagnosis
    new_cal = diagnose_sensor_issue()
    
    # Test discretization
    test_discretization_with_new_calibration(new_cal)
    
    # Suggest adaptive solution
    create_adaptive_calibration()
    
    print("\n" + "=" * 70)
    print("NEXT STEPS:")
    print("=" * 70)
    print("1. Review the new calibration values")
    print("2. Update hardware_adapter.py with accurate per-sensor values")
    print("3. OR use adaptive thresholds (recommended)")
    print("\nThe key insight: Each sensor needs its OWN calibration!")

if __name__ == "__main__":
    main()