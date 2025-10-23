#!/usr/bin/env python3
"""
Quick non-interactive test of the enhanced tackle bag detector.
"""

import cv2
import os
from enhanced_tackle_bag_detector import EnhancedTackleBagDetector

def test_detector():
    """Test the enhanced detector on a few frames."""
    print("🧪 Testing Enhanced Tackle Bag Detector...")
    
    detector = EnhancedTackleBagDetector()
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return False
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return False
    
    print("📹 Testing detection on first 5 frames...")
    
    for i in range(5):
        ret, frame = cap.read()
        if not ret:
            break
        
        detection = detector.detect(frame)
        if detection:
            print(f"✅ Frame {i}: {detection['orientation']} tackle bag detected")
            print(f"   Confidence: {detection['confidence']:.2f}")
            print(f"   Aspect ratio: {detection['aspect_ratio']:.2f}")
            print(f"   Area: {detection['area']:.0f} pixels")
        else:
            print(f"❌ Frame {i}: No tackle bag detected")
    
    cap.release()
    print("✅ Detector test completed!")
    return True

if __name__ == "__main__":
    test_detector()
