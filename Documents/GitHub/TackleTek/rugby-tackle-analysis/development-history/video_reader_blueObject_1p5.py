import cv2
import numpy as np
import matplotlib.pyplot as plt

def detect_blue_rectangle(frame):
    """
    Detect blue rectangular object and return its contour and bounding box
    """
    # Convert BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define blue color range in HSV
    lower_blue = np.array([100, 50, 100])
    upper_blue = np.array([140, 230, 230])
    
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
        
        # Draw the rectangle and add measurements
        annotated_frame = frame.copy()
        cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Add measurements (pixel to cm conversion would need calibration)
        cv2.putText(annotated_frame, f'Height: {h}px (135cm)', (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f'Width: {w}px (46cm)', (x, y - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return annotated_frame, (x, y, w, h), aspect_ratio
    
    return frame, None, None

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

def read_and_analyze_frames(video_path, num_frames=2):
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return None
    
    frame_count = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    while frame_count < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Get frame size
        frame_height, frame_width = frame.shape[:2]
        print(f"Frame {frame_count + 1}: Size = {frame_width}x{frame_height}")
        
        # Process the frame
        annotated_frame, dimensions, aspect_ratio = detect_blue_rectangle(frame)
        
        if dimensions:
            x, y, w, h = dimensions
            print(f"Frame {frame_count + 1}: Object detected")
            print(f"Position: Top-left ({x}, {y}), Top-right ({x + w}, {y}), Bottom-left ({x}, {y + h}), Bottom-right ({x + w}, {y + h})")
            print(f"Dimensions: {w}px × {h}px")
            print(f"Aspect ratio: {aspect_ratio:.2f} (Expected: 3.00)")
            
            # Calculate pixel size based on the known dimensions of the blue object
            pixel_size_cm = 135 / h  # cm per pixel
            pixel_spacing = int(50 / pixel_size_cm)  # 0.5 meters in pixels
            
            # Annotate the frame with the specified lines
            annotated_frame = annotate_frame_with_lines(annotated_frame, pixel_spacing)
        
        # Calculate time in seconds
        time_in_seconds = frame_count / fps
        
        # Display results
        plt.figure(figsize=(15, 10))
        plt.imshow(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title(f'Detected Blue Rectangle - Frame {frame_count + 1} - Time {time_in_seconds:.2f}s')
        plt.show()
        
        frame_count += 1
    
    cap.release()

# Run the analysis
video_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
read_and_analyze_frames(video_path, num_frames=10)