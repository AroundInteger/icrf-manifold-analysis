import cv2
import matplotlib.pyplot as plt
import os
import numpy as np

def read_video_segment(video_path, duration_seconds=2):
    abs_path = os.path.abspath(video_path)
    print(f"Attempting to read video from: {abs_path}")
    
    cap = cv2.VideoCapture(abs_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file at {abs_path}")
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = 1#int(fps * duration_seconds)
    frames = []
    
    print(f"Reading {duration_seconds} seconds at {fps} fps = {total_frames} frames")
    
    for frame_count in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            print(f"Could only read {frame_count} frames")
            break
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        print(f"Read frame {frame_count + 1}/{total_frames}")
    
    cap.release()
    return frames

def plot_frames(frames):
    num_frames = len(frames)
    # Calculate grid dimensions for a square-ish grid
    grid_size = int(np.ceil(np.sqrt(num_frames)))
    
    # Create figure
    plt.figure(figsize=(20, 20))
    
    # Plot each frame
    for i, frame in enumerate(frames):
        plt.subplot(grid_size, grid_size, i + 1)
        plt.imshow(frame)
        plt.axis('off')
        plt.title(f'Frame {i + 1}')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    video_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    
    frames = read_video_segment(video_path, duration_seconds=2)
    
    if frames:
        print(f"Successfully read {len(frames)} frames")
        plot_frames(frames)