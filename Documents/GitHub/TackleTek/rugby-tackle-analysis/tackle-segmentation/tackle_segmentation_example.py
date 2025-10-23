#!/usr/bin/env python3
"""
Simple example of how to use the tackle segmentation system.
This is a minimal example that shows the basic usage pattern.
"""

from tackle_segmentation_system import TackleSegmentationSystem

def main():
    """Simple example of tackle segmentation."""
    
    # 1. Initialize the system
    segmenter = TackleSegmentationSystem(
        pre_tackle_buffer=90,   # 3 seconds before tackle
        post_tackle_buffer=60,  # 2 seconds after tackle
        min_tackle_duration=30, # 1 second minimum duration
        orientation_stability_frames=5
    )
    
    # 2. Analyze video for tackle events
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    output_dir = "tackle_segments"
    
    print("🔍 Analyzing video for tackle events...")
    tackle_events = segmenter.analyze_video(video_path, output_dir)
    
    # 3. Create individual clips
    if tackle_events:
        print(f"✂️ Creating {len(tackle_events)} tackle clips...")
        clip_paths = segmenter.create_tackle_clips(video_path, tackle_events, output_dir)
        
        print(f"✅ Success! Created {len(clip_paths)} tackle clips")
        print(f"📁 Output directory: {output_dir}")
    else:
        print("❌ No tackle events detected")

if __name__ == "__main__":
    main()
