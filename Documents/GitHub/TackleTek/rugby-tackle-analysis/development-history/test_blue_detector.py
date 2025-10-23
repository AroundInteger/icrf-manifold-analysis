#!/usr/bin/env python3

import sys
from video_analyzer import VideoAnalyzer

def main():
    # Test with blue rectangle detector
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    output_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/annotated_output_blue.mp4"
    
    # Process only 300 frames starting from frame 0
    max_frames = 300
    start_frame = 0
    
    print(f"Running blue rectangle detector analysis:")
    print(f"Input: {video_path}")
    print(f"Output: {output_path}")
    print(f"Max frames: {max_frames}")
    print(f"Start frame: {start_frame}")
    print("-" * 50)
    
    # Run the analysis
    analyzer = VideoAnalyzer(video_path, output_path, max_frames)
    analyzer.analyze(start_frame)
    
    print("-" * 50)
    print("Analysis complete!")

if __name__ == "__main__":
    main()
