import sys
from rugby_tackle_analyzer import RugbyTackleAnalyzer

def main():
    # Hardcoded paths for input and output files
    #video_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    #output_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/anno_class_opt_1.mp4"
    #video_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/video cut 1.mp4"
    #output_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/video cut 1a.mp4"
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    output_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/annotated_output_latest.mp4"


    # Run the analysis
    analyzer = RugbyTackleAnalyzer(video_path, output_path)
    analyzer.analyze()

if __name__ == "__main__":
    main()