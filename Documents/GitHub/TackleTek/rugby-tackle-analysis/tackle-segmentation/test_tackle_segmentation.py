#!/usr/bin/env python3
"""
Test script for the tackle segmentation system.
This script demonstrates how to use the system to detect and segment tackle events.
"""

import os
import sys
import cv2
import time
from tackle_segmentation_system import TackleSegmentationSystem

def test_enhanced_detector():
    """Test the enhanced tackle bag detector on a sample frame."""
    print("🧪 Testing Enhanced Tackle Bag Detector...")
    
    from enhanced_tackle_bag_detector import EnhancedTackleBagDetector
    
    detector = EnhancedTackleBagDetector()
    
    # Test with a sample video frame
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return False
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return False
    
    # Read a few frames to test detection
    for i in range(5):
        ret, frame = cap.read()
        if not ret:
            break
        
        detection = detector.detect(frame)
        if detection:
            print(f"✅ Frame {i}: {detection['orientation']} tackle bag detected (confidence: {detection['confidence']:.2f})")
            
            # Draw detection on frame
            frame_with_detection = detector.draw_detection(frame, detection)
            
            # Save test frame
            test_output_path = f"test_detection_frame_{i}.jpg"
            cv2.imwrite(test_output_path, frame_with_detection)
            print(f"💾 Saved test frame: {test_output_path}")
        else:
            print(f"❌ Frame {i}: No tackle bag detected")
    
    cap.release()
    return True

def run_tackle_segmentation():
    """Run the complete tackle segmentation system."""
    print("🎬 Running Tackle Segmentation System...")
    
    # Configuration
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    output_dir = "tackle_segments"
    
    # Check if video exists
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        print("Please ensure TEST 1.MOV is in the src/ directory")
        return False
    
    print(f"📹 Input video: {video_path}")
    print(f"📁 Output directory: {output_dir}")
    
    # Initialize segmentation system
    segmenter = TackleSegmentationSystem(
        pre_tackle_buffer=90,   # 3 seconds before impact
        post_tackle_buffer=60,  # 2 seconds after impact
        min_tackle_duration=30, # 1 second minimum
        orientation_stability_frames=5
    )
    
    try:
        print("\n🔍 Step 1: Analyzing video for tackle events...")
        start_time = time.time()
        
        # Analyze video to detect tackle events
        tackle_events = segmenter.analyze_video(video_path, output_dir)
        
        analysis_time = time.time() - start_time
        print(f"⏱️ Analysis completed in {analysis_time:.1f} seconds")
        
        if not tackle_events:
            print("❌ No tackle events detected!")
            print("💡 Try adjusting detection parameters or check if the video contains tackle events")
            return False
        
        print(f"\n🎯 Step 2: Found {len(tackle_events)} tackle events!")
        
        # Display event details
        for i, event in enumerate(tackle_events):
            duration = (event.end_frame - event.start_frame) / 30.0  # Assuming 30fps
            print(f"  Tackle {i+1}: Frames {event.start_frame}-{event.end_frame} "
                  f"({duration:.1f}s), Confidence: {event.confidence:.2f}")
        
        print(f"\n✂️ Step 3: Creating individual tackle clips...")
        clip_start_time = time.time()
        
        # Create individual video clips
        clip_paths = segmenter.create_tackle_clips(video_path, tackle_events, output_dir)
        
        clip_time = time.time() - clip_start_time
        print(f"⏱️ Clip creation completed in {clip_time:.1f} seconds")
        
        # Summary
        total_time = time.time() - start_time
        print(f"\n🎉 SUCCESS! Complete processing took {total_time:.1f} seconds")
        print(f"📊 Results:")
        print(f"  • Tackle events detected: {len(tackle_events)}")
        print(f"  • Video clips created: {len(clip_paths)}")
        print(f"  • Output directory: {output_dir}")
        print(f"  • Metadata file: {output_dir}/tackle_analysis_metadata.json")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during processing: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_quick_test():
    """Run a quick test on a small portion of the video."""
    print("⚡ Running Quick Test (first 1000 frames)...")
    
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    output_dir = "quick_test_segments"
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return False
    
    # Initialize with smaller buffers for quick test
    segmenter = TackleSegmentationSystem(
        pre_tackle_buffer=30,   # 1 second before
        post_tackle_buffer=30,  # 1 second after
        min_tackle_duration=15, # 0.5 second minimum
        orientation_stability_frames=3
    )
    
    try:
        # Process only first 1000 frames
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Could not open video: {video_path}")
            return False
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        test_frames = min(1000, total_frames)
        
        print(f"📊 Testing on first {test_frames} frames of {total_frames} total frames")
        
        # Process frames
        frame_number = 0
        while frame_number < test_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            detection = segmenter.detector.detect_with_tracking(frame, frame_number)
            segmenter._process_detection(detection)
            segmenter._check_for_tackle_events()
            
            segmenter.detection_history.append({
                'frame': frame_number,
                'detection': detection,
                'orientation': detection['orientation'] if detection else None
            })
            
            frame_number += 1
            
            if frame_number % 100 == 0:
                print(f"📈 Processed {frame_number}/{test_frames} frames")
        
        cap.release()
        
        print(f"✅ Quick test completed!")
        print(f"🎯 Found {len(segmenter.tackle_events)} tackle events in first {test_frames} frames")
        
        if segmenter.tackle_events:
            for i, event in enumerate(segmenter.tackle_events):
                print(f"  Tackle {i+1}: Frame {event.impact_frame}, Confidence: {event.confidence:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during quick test: {e}")
        return False

def main():
    """Main test function."""
    print("🏈 Tackle Segmentation System Test")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not os.path.exists("enhanced_tackle_bag_detector.py"):
        print("❌ Please run this script from the working_system directory")
        return
    
    print("Choose test mode:")
    print("1. Quick test (first 1000 frames)")
    print("2. Full video analysis")
    print("3. Test detector only")
    
    try:
        choice = input("Enter choice (1-3): ").strip()
        
        if choice == "1":
            success = run_quick_test()
        elif choice == "2":
            success = run_tackle_segmentation()
        elif choice == "3":
            success = test_enhanced_detector()
        else:
            print("❌ Invalid choice")
            return
        
        if success:
            print("\n🎉 Test completed successfully!")
        else:
            print("\n❌ Test failed")
            
    except KeyboardInterrupt:
        print("\n⏹️ Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")

if __name__ == "__main__":
    main()
