import sys
from video_analyzer_update_1 import VideoAnalyzer

def main():
    # Hardcoded paths for input and output files
    video_path = "/Users/rowanbrown/Library/Mobile Documents/com~apple~CloudDocs/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    output_path = "/Users/rowanbrown/Library/Mobile Documents/com~apple~CloudDocs/Documents/GitHub/TEST/pose-estimation-project/src/annotated_output_12_class.mp4"

    # Run the analysis
    analyzer = VideoAnalyzer(video_path, output_path, num_frames=300)
    analyzer.analyze(start_frame=200)

if __name__ == "__main__":
    main()