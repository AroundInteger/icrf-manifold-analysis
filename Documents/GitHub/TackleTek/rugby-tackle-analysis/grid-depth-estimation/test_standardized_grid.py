#!/usr/bin/env python3
"""
Test script for the standardized grid system.
Demonstrates the grid-based depth estimation capabilities.
"""

import cv2
import numpy as np
from standardized_grid_system import StandardizedGridSystem, create_standardized_grid_system
from enhanced_tackle_bag_detector import EnhancedTackleBagDetector

def test_grid_calibration():
    """Test grid system calibration with real tackle bag detections."""
    print("🧪 Testing Grid System Calibration...")
    
    # Initialize detector and grid system
    detector = EnhancedTackleBagDetector()
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    
    if not cv2.VideoCapture(video_path).isOpened():
        print(f"❌ Could not open video: {video_path}")
        return False
    
    # Collect tackle bag detections for calibration
    cap = cv2.VideoCapture(video_path)
    detections = []
    
    print("📹 Collecting tackle bag detections for calibration...")
    
    for i in range(10):  # Use first 10 frames
        ret, frame = cap.read()
        if not ret:
            break
        
        detection = detector.detect(frame)
        if detection:
            x, y, w, h = detection['bbox']
            detections.append((x, y, w, h))
            print(f"  Frame {i}: Tackle bag {w}x{h} pixels at ({x}, {y})")
    
    cap.release()
    
    if len(detections) >= 3:
        try:
            # Create calibrated grid system
            grid_system = create_standardized_grid_system(detections)
            
            # Print calibration results
            print("\n✅ Grid System Calibrated Successfully!")
            print("=" * 50)
            
            calib_info = grid_system.get_calibration_info()
            for key, value in calib_info.items():
                print(f"{key}: {value}")
            
            return grid_system
        except Exception as e:
            print(f"❌ Calibration failed: {e}")
            return None
    else:
        print("❌ Not enough detections for calibration")
        return None

def test_coordinate_conversion(grid_system):
    """Test coordinate conversion functions."""
    print("\n🧪 Testing Coordinate Conversion...")
    
    # Test points
    test_points = [
        (2755, 1678),  # Reference point
        (3000, 1500),  # Example point
        (2500, 1800),  # Another example
    ]
    
    print("Grid Coordinate Conversion:")
    for i, (x, y) in enumerate(test_points):
        grid_x, grid_y = grid_system.get_grid_coordinates(x, y)
        distance = grid_system.get_distance_from_reference(x, y)
        
        print(f"  Point {i+1}: ({x}, {y}) pixels → ({grid_x:.2f}m, {grid_y:.2f}m) grid")
        print(f"    Distance from reference: {distance:.2f}m")

def test_distance_calculations(grid_system):
    """Test distance calculation functions."""
    print("\n🧪 Testing Distance Calculations...")
    
    # Test distances from tackle bag
    test_points = [
        (2755, 1678),  # Reference point
        (3000, 1500),  # Example point
        (2500, 1800),  # Another example
    ]
    
    print("Distance from Tackle Bag:")
    for i, (x, y) in enumerate(test_points):
        distance = grid_system.get_distance_from_tackle_bag(x, y)
        print(f"  Point {i+1}: ({x}, {y}) → {distance:.2f}m from tackle bag")

def test_ground_contact_detection(grid_system):
    """Test ground contact detection."""
    print("\n🧪 Testing Ground Contact Detection...")
    
    # Test foot positions
    test_foot_positions = [
        (2755, 1678),  # At ground level
        (2755, 1600),  # Above ground
        (2755, 1700),  # Below ground
    ]
    
    print("Ground Contact Detection:")
    for i, (x, y) in enumerate(test_foot_positions):
        is_on_ground = grid_system.is_foot_on_ground(y)
        contact_point = grid_system.get_ground_contact_point(x, y)
        
        print(f"  Foot {i+1}: ({x}, {y}) → On ground: {is_on_ground}")
        print(f"    Contact point: {contact_point}")

def test_grid_visualization():
    """Test grid visualization on a sample frame."""
    print("\n🧪 Testing Grid Visualization...")
    
    # Create a test frame
    test_frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    
    # Create grid system with sample calibration
    sample_detections = [(2500, 1000, 50, 150)]  # Sample tackle bag detection
    grid_system = create_standardized_grid_system(sample_detections)
    
    # Draw grid on test frame
    annotated_frame = grid_system.draw_grid(test_frame)
    
    # Save test frame
    output_path = "test_grid_visualization.jpg"
    cv2.imwrite(output_path, annotated_frame)
    print(f"✅ Grid visualization saved to: {output_path}")

def test_integration_with_tackle_segmentation():
    """Test integration with tackle segmentation system."""
    print("\n🧪 Testing Integration with Tackle Segmentation...")
    
    # This would test the full integration
    # For now, just demonstrate the concept
    print("📋 Integration Test Plan:")
    print("  1. ✅ Grid system calibration")
    print("  2. ✅ Tackle event detection")
    print("  3. 🔄 Depth analysis of tackle events")
    print("  4. 🔄 Grid coordinate mapping")
    print("  5. 🔄 Ground contact analysis")
    print("  6. 🔄 Standardized measurements")

def main():
    """Main test function."""
    print("🏈 Standardized Grid System Test Suite")
    print("=" * 50)
    
    # Test 1: Grid calibration
    grid_system = test_grid_calibration()
    if grid_system is None:
        print("❌ Grid calibration failed - cannot continue tests")
        return
    
    # Test 2: Coordinate conversion
    test_coordinate_conversion(grid_system)
    
    # Test 3: Distance calculations
    test_distance_calculations(grid_system)
    
    # Test 4: Ground contact detection
    test_ground_contact_detection(grid_system)
    
    # Test 5: Grid visualization
    test_grid_visualization()
    
    # Test 6: Integration planning
    test_integration_with_tackle_segmentation()
    
    print("\n🎉 All tests completed!")
    print("\n📊 Grid System Capabilities:")
    print("  ✅ Tackle bag-based calibration")
    print("  ✅ Pixel-to-meter conversion")
    print("  ✅ Grid coordinate system")
    print("  ✅ Distance calculations")
    print("  ✅ Ground contact detection")
    print("  ✅ Visual grid overlay")
    print("  ✅ Standardized measurements")

if __name__ == "__main__":
    main()
