#!/usr/bin/env python3

import sys
from rugby_tackle_analyzer_limited import RugbyTackleAnalyzerLimited

def main():
    # Test with limited frames for quick results
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    output_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/annotated_output_limited.mp4"
    
    # Process only 200 frames starting from frame 100
    max_frames = 200
    start_frame = 100
    
    print(f"Running limited analysis:")
    print(f"Input: {video_path}")
    print(f"Output: {output_path}")
    print(f"Max frames: {max_frames}")
    print(f"Start frame: {start_frame}")
    print("-" * 50)
    
    # Run the analysis
    analyzer = RugbyTackleAnalyzerLimited(video_path, output_path, max_frames, start_frame)
    analyzer.analyze()
    
    print("-" * 50)
    print("Analysis complete!")

if __name__ == "__main__":
    main()
