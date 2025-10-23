import cv2
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

def detect_blue_rectangle(frame):
    """
    Detect blue rectangular object and return its contour and bounding box
    """
    # Convert BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define blue color range in HSV
    lower_blue = np.array([100, 50, 100])
    upper_blue = np.array([140, 220, 220])
    
    # Create a mask for blue colors
    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Noise removal using morphological operations
    kernel = np.ones((10,10), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Get the largest contour (assuming it's our blue rectangle)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get the bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Calculate aspect ratio
        aspect_ratio = h / w  # Should be close to 3.0
        
        # Adjust bounding box to maintain 1:3 aspect ratio
        if aspect_ratio < 3:
            new_h = int(w * 3)
            y = max(0, y - (new_h - h) // 2)
            h = new_h
        elif aspect_ratio > 3:
            new_w = int(h / 3)
            x = max(0, x - (new_w - w) // 2)
            w = new_w
        
        return (x, y, w, h)
    
    return None

def draw_grid(frame, num_grid_lines=10):
    """
    Draw a grid over the entire frame
    """
    height, width, _ = frame.shape
    for i in range(1, num_grid_lines):
        # Vertical grid lines
        cv2.line(frame, (i * width // num_grid_lines, 0), (i * width // num_grid_lines, height), (0, 255, 255), 1)
        # Horizontal grid lines
        cv2.line(frame, (0, i * height // num_grid_lines), (width, i * height // num_grid_lines), (0, 255, 255), 1)
    return frame

def read_and_analyze_frames(video_path, output_path, num_frames=500):
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return None
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Initialize VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Variables to store the sum of boundaries for averaging
    sum_x, sum_y, sum_w, sum_h = 0, 0, 0, 0
    frame_count = 0
    
    # Process the first 10 frames to calculate the average boundary
    for _ in range(10):
        ret, frame = cap.read()
        if not ret:
            break
        
        dimensions = detect_blue_rectangle(frame)
        if dimensions:
            x, y, w, h = dimensions
            sum_x += x
            sum_y += y
            sum_w += w
            sum_h += h
            frame_count += 1
    
    # Calculate the average boundary
    avg_x = sum_x // frame_count
    avg_y = sum_y // frame_count
    avg_w = sum_w // frame_count
    avg_h = sum_h // frame_count
    
    # Calculate pixel size based on the known dimensions of the blue object
    # Assuming the blue object is 135 cm in height and 46 cm in width
    pixel_size_cm = 135 / avg_h  # cm per pixel
    
    # Reset the video capture to start from the beginning
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_count = 0
    
    while frame_count < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Use the average boundary for the blue object
        x, y, w, h = avg_x, avg_y, avg_w, avg_h
        
        # Draw the rectangle and add measurements
        annotated_frame = frame.copy()
        cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(annotated_frame, f'Height: {h}px (135cm)', (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f'Width: {w}px (46cm)', (x, y - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw grid over the entire frame
        annotated_frame = draw_grid(annotated_frame)
        
        # Process the frame for pose detection
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                annotated_frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
            )
            
            # Calculate the distance between the human and the blue object using the right shoulder
            right_shoulder = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            shoulder_x, shoulder_y = int(right_shoulder.x * frame.shape[1]), int(right_shoulder.y * frame.shape[0])
            distance = np.sqrt((shoulder_x - x)**2 + (shoulder_y - y)**2)
            
            # Convert distance to meters
            distance_in_meters = distance * pixel_size_cm / 100
            
            if distance_in_meters <= 0.5:
                print(f"Human is within 1 meter of the blue object at frame {frame_count + 1}")
                break
        
        # Write the annotated frame to the output video
        out.write(annotated_frame)
        
        frame_count += 1
    
    cap.release()
    out.release()
    pose.close()

# Run the analysis
video_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
output_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/annotated_output_3.mp4"
read_and_analyze_frames(video_path, output_path, num_frames=500)