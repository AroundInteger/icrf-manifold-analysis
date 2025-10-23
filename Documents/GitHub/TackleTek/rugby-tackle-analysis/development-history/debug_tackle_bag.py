#!/usr/bin/env python3

import cv2
import numpy as np
import mediapipe as mp
import os

def debug_tackle_bag_detection(video_path, frame_number=150):
    """Debug tackle bag detection by showing what the algorithm sees"""
    
    print(f"Debugging tackle bag detection on frame {frame_number}")
    
    # Initialize pose detector
    pose = mp.solutions.pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {fps} FPS, {total_frames} total frames")
    
    # Jump to specific frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    
    if not ret:
        print(f"Error: Could not read frame {frame_number}")
        cap.release()
        return
    
    print(f"Frame shape: {frame.shape}")
    
    # Check for pose detection
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(frame_rgb)
    
    if results.pose_landmarks:
        print("✓ Pose detected in this frame")
        
        # Draw pose landmarks
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
    else:
        print("❌ No pose detected in this frame")
    
    # Try tackle bag detection with current settings
    print("\n=== Tackle Bag Detection Debug ===")
    
    # Current green color range
    lower_green = np.array([33, 209, 83])
    upper_green = np.array([80, 255, 216])
    
    print(f"Looking for green colors in range:")
    print(f"Lower: {lower_green}")
    print(f"Upper: {upper_green}")
    
    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Create mask
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Apply morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"Found {len(contours)} contours")
    
    # Check each contour
    target_ratio = 0.33
    ratio_tolerance = 0.1
    min_height = 300
    min_coverage = 70
    
    valid_detections = []
    
    for i, contour in enumerate(contours):
        x, y, w, h = cv2.boundingRect(contour)
        if h == 0:
            continue
            
        current_ratio = w / h
        coverage = np.sum(mask_cleaned[y:y+h, x:x+w] == 255) / (w * h) * 100
        
        print(f"\nContour {i+1}:")
        print(f"  Position: ({x}, {y})")
        print(f"  Size: {w}x{h} pixels")
        print(f"  Ratio: {current_ratio:.3f} (target: {target_ratio:.3f} ± {ratio_tolerance:.3f})")
        print(f"  Coverage: {coverage:.1f}% (min: {min_coverage}%)")
        print(f"  Height: {h}px (min: {min_height}px)")
        
        # Check criteria
        ratio_ok = abs(current_ratio - target_ratio) <= ratio_tolerance
        height_ok = h >= min_height
        coverage_ok = coverage >= min_coverage
        
        print(f"  Ratio OK: {ratio_ok}")
        print(f"  Height OK: {height_ok}")
        print(f"  Coverage OK: {coverage_ok}")
        
        if ratio_ok and height_ok and coverage_ok:
            print(f"  ✅ VALID DETECTION!")
            valid_detections.append((x, y, w, h))
        else:
            print(f"  ❌ Failed criteria")
    
    print(f"\nTotal valid detections: {len(valid_detections)}")
    
    # Create debug visualization
    debug_frame = frame.copy()
    
    # Draw all contours
    cv2.drawContours(debug_frame, contours, -1, (0, 255, 255), 2)  # Yellow for all contours
    
    # Draw valid detections in green
    for x, y, w, h in valid_detections:
        cv2.rectangle(debug_frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
        cv2.putText(debug_frame, "TACKLE BAG", (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Save debug images
    cv2.imwrite("debug_original_frame.jpg", frame)
    cv2.imwrite("debug_mask.jpg", mask)
    cv2.imwrite("debug_mask_cleaned.jpg", mask_cleaned)
    cv2.imwrite("debug_contours.jpg", debug_frame)
    
    print("\nDebug images saved:")
    print("- debug_original_frame.jpg")
    print("- debug_mask.jpg") 
    print("- debug_mask_cleaned.jpg")
    print("- debug_contours.jpg")
    
    # Show HSV color distribution
    print(f"\nHSV color analysis:")
    print(f"HSV image shape: {hsv.shape}")
    print(f"HSV value range: H={hsv[:,:,0].min()}-{hsv[:,:,0].max()}, S={hsv[:,:,1].min()}-{hsv[:,:,1].max()}, V={hsv[:,:,2].min()}-{hsv[:,:,2].max()}")
    
    # Sample some colors from the image
    print(f"\nSample colors from frame:")
    sample_points = [(frame.shape[1]//4, frame.shape[0]//4), 
                     (frame.shape[1]//2, frame.shape[0]//2),
                     (3*frame.shape[1]//4, 3*frame.shape[0]//4)]
    
    for i, (x, y) in enumerate(sample_points):
        bgr = frame[y, x]
        hsv_val = hsv[y, x]
        print(f"  Point {i+1} ({x}, {y}): BGR={bgr}, HSV={hsv_val}")
    
    cap.release()
    pose.close()

if __name__ == "__main__":
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    debug_tackle_bag_detection(video_path, frame_number=150)
