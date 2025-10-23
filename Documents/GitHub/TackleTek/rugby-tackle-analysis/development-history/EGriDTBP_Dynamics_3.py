import cv2
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7)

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

def draw_dashed_line(frame, start_point, end_point, color, thickness=1, dash_length=10):
    """
    Draw a dashed line on the frame from start_point to end_point.
    """
    x1, y1 = start_point
    x2, y2 = end_point
    line_length = int(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
    for i in range(0, line_length, 2 * dash_length):
        start = (int(x1 + (x2 - x1) * i / line_length), int(y1 + (y2 - y1) * i / line_length))
        end = (int(x1 + (x2 - x1) * (i + dash_length) / line_length), int(y1 + (y2 - y1) * (i + dash_length) / line_length))
        cv2.line(frame, start, end, color, thickness)

def annotate_frame_with_lines(frame, pixel_spacing):
    """
    Annotate the frame with lines:
    1. A horizontal line from (0, 1678) to (3840, 1678)
    2. Vertical lines at intervals of pixel_spacing from (2755, 1678) to (2755, 0)
    3. Horizontal lines at intervals of pixel_spacing from (0, 1678) to (3840, 1678 - pixel_spacing)
    """
    # Draw the horizontal line
    draw_dashed_line(frame, (0, 1678), (3840, 1678), (0, 255, 255), 1)
    
    # Draw the vertical lines
    for i in range(-10, 11):  # Adjust the range as needed
        x_pos = 2755 + i * pixel_spacing
        if 0 <= x_pos <= 3840:
            draw_dashed_line(frame, (x_pos, 1678), (x_pos, 0), (0, 255, 255), 1)
    
    # Draw the additional horizontal lines
    for i in range(1, 11):  # Adjust the range as needed
        y_pos = 1678 - i * pixel_spacing
        if y_pos >= 0:
            draw_dashed_line(frame, (0, y_pos), (3840, y_pos), (0, 255, 255), 1)
    
    return frame

def read_and_analyze_frames(video_path, output_path, num_frames=500):
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return None
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Initialize VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    # Variables to store the sum of boundaries for averaging
    sum_x, sum_y, sum_w, sum_h = 0, 0, 0, 0
    frame_count = 0
    
    # Variables to store landmark positions and speeds
    shoulder_positions = []
    hip_positions = []
    knee_positions = []
    ankle_positions = []
    ankle_distances = []
    shoulder_distances = []
    hip_distances = []
    shoulder_speeds = []
    hip_speeds = []
    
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
    pixel_spacing = int(50 / pixel_size_cm)  # 0.5 meters in pixels
    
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
        
        # Annotate the frame with the specified lines
        annotated_frame = annotate_frame_with_lines(annotated_frame, pixel_spacing)
        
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
            
            # Get the right shoulder, right hip, and right ankle landmarks
            right_shoulder = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            right_hip = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
            right_ankle = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ANKLE]
            shoulder_x, shoulder_y = int(right_shoulder.x * frame.shape[1]), int(right_shoulder.y * frame.shape[0])
            hip_x, hip_y = int(right_hip.x * frame.shape[1]), int(right_hip.y * frame.shape[0])
            ankle_x, ankle_y = int(right_ankle.x * frame.shape[1]), int(right_ankle.y * frame.shape[0])
            
            # Get the right knee landmark
            right_knee = results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_KNEE]
            knee_x, knee_y = int(right_knee.x * frame.shape[1]), int(right_knee.y * frame.shape[0])
            
            # Store the positions
            shoulder_positions.append((shoulder_x, shoulder_y))
            hip_positions.append((hip_x, hip_y))
            knee_positions.append((knee_x, knee_y))
            ankle_positions.append((ankle_x, ankle_y))
            
            # Draw the current and previous positions
            for i in range(1, len(shoulder_positions)):
                cv2.line(annotated_frame, shoulder_positions[i-1], shoulder_positions[i], (245, 117, 66), 2)
                cv2.line(annotated_frame, hip_positions[i-1], hip_positions[i], (245, 66, 230), 2)
                cv2.line(annotated_frame, knee_positions[i-1], knee_positions[i], (66, 245, 66), 2)
                cv2.line(annotated_frame, ankle_positions[i-1], ankle_positions[i], (66, 245, 230), 2)
            
            # Draw the current positions
            cv2.circle(annotated_frame, (shoulder_x, shoulder_y), 5, (245, 117, 66), -1)
            cv2.circle(annotated_frame, (hip_x, hip_y), 5, (245, 66, 230), -1)
            cv2.circle(annotated_frame, (knee_x, knee_y), 5, (66, 245, 66), -1)
            cv2.circle(annotated_frame, (ankle_x, ankle_y), 5, (66, 245, 230), -1)
            
            # Annotate the heights with filled circles with increased radii
            cv2.circle(annotated_frame, (x + w // 2, shoulder_y), 20, (245, 117, 66), -1)  # Right shoulder height
            cv2.circle(annotated_frame, (x + w // 2, hip_y), 20, (245, 66, 230), -1)       # Right hip height
            cv2.circle(annotated_frame, (x + w // 2, knee_y), 20, (66, 245, 66), -1)      # Right knee height
            cv2.circle(annotated_frame, (x + w // 2, ankle_y), 20, (66, 245, 230), -1)      # Right ankle height
            
            # Calculate the distance of the right ankle from the point (2755, 1678)
            ankle_distance = np.sqrt((ankle_x - 2755)**2 + (ankle_y - 1678)**2)
            ankle_distances.append(ankle_distance)
            
            # Calculate the distance of the right shoulder from the point (2755, 1678)
            shoulder_distance = np.sqrt((shoulder_x - 2755)**2 + (shoulder_y - 1678)**2)
            shoulder_distances.append(shoulder_distance)
            
            # Calculate the distance of the right hip from the point (2755, 1678)
            hip_distance = np.sqrt((hip_x - 2755)**2 + (hip_y - 1678)**2)
            hip_distances.append(hip_distance)
            
            # Calculate the distance between the human and the blue object using the right shoulder
            distance = np.sqrt((shoulder_x - (x + w // 2))**2 + (shoulder_y - shoulder_y)**2)
            
            # Convert distance to meters
            distance_in_meters = distance * pixel_size_cm / 100
            
            if distance < pixel_spacing:
                print(f"Human is within 0.5 meter of the blue object at frame {frame_count + 1}")
                break

            cv2.putText(annotated_frame, f'Shoulder_Distance: {distance:.2f}', (x -3*w, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 2)
        
        # Write the annotated frame to the output video
        out.write(annotated_frame)
        
        frame_count += 1
    
    cap.release()
    out.release()
    pose.close()
    
    # Calculate speeds
    for i in range(1, len(shoulder_positions)):
        shoulder_speed = np.sqrt((shoulder_positions[i][0] - shoulder_positions[i-1][0])**2 + 
                                 (shoulder_positions[i][1] - shoulder_positions[i-1][1])**2) * fps
        hip_speed = np.sqrt((hip_positions[i][0] - hip_positions[i-1][0])**2 + 
                            (hip_positions[i][1] - hip_positions[i-1][1])**2) * fps
        shoulder_speeds.append(shoulder_speed)
        hip_speeds.append(hip_speed)
    
    # Plot the relative positions of the shoulder and hip landmarks
    plt.figure(figsize=(15, 10))
    shoulder_positions = np.array(shoulder_positions)
    hip_positions = np.array(hip_positions)
    plt.plot(shoulder_positions[:, 0], shoulder_positions[:, 1], label='Right Shoulder')
    plt.plot(hip_positions[:, 0], hip_positions[:, 1], label='Right Hip')
    plt.xlabel('X Position (pixels)')
    plt.ylabel('Y Position (pixels)')
    plt.title('Relative Positions of Right Shoulder and Right Hip')
    plt.legend()
    plt.gca().invert_yaxis()
    plt.show()
    
    # Plot the speeds of the shoulder and hip landmarks
    plt.figure(figsize=(15, 10))
    plt.plot(shoulder_speeds, label='Right Shoulder Speed')
    plt.plot(hip_speeds, label='Right Hip Speed')
    plt.xlabel('Frame')
    plt.ylabel('Speed (pixels/second)')
    plt.title('Speed of Right Shoulder and Right Hip')
    plt.legend()
    plt.show()
    
    # Plot the distances of the right shoulder, right hip, and right ankle from the point (2755, 1678) as a function of time
    plt.figure(figsize=(15, 10))
    plt.plot(ankle_distances, label='Right Ankle Distance')
    plt.plot(shoulder_distances, label='Right Shoulder Distance')
    plt.plot(hip_distances, label='Right Hip Distance')
    plt.xlabel('Frame')
    plt.ylabel('Distance (pixels)')
    plt.title('Distances from Point (2755, 1678)')
    plt.legend()
    plt.show()

# Run the analysis
video_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
output_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/annotated_output_8.mp4"
read_and_analyze_frames(video_path, output_path, num_frames=500)