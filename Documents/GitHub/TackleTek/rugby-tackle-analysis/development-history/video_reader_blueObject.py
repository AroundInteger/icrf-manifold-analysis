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
    # You might need to adjust these values based on your specific blue shade
    lower_blue = np.array([100, 50, 100])
    upper_blue = np.array([140,220, 220])
    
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
        aspect_ratio = h/w  # Should be close to 135/46 ≈ 2.93
        
        # Draw the rectangle and add measurements
        annotated_frame = frame.copy()
        cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Add measurements (pixel to cm conversion would need calibration)
        cv2.putText(annotated_frame, f'Height: {h}px (135cm)', (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f'Width: {w}px (46cm)', (x, y-30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return annotated_frame, (x, y, w, h), aspect_ratio
    
    return frame, None, None

# Modify your existing code to use this function
def read_and_analyze_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return None
    
    # Read first frame
    ret, frame = cap.read()
    if ret:
        # Process the frame
        annotated_frame, dimensions, aspect_ratio = detect_blue_rectangle(frame)
        
        if dimensions:
            x, y, w, h = dimensions
            print(f"Object detected:")
            print(f"Position: ({x}, {y})")
            print(f"Dimensions: {w}px × {h}px")
            print(f"Aspect ratio: {aspect_ratio:.2f} (Expected: {135/46:.2f})")
        
        # Display results
        plt.figure(figsize=(15, 10))
        plt.imshow(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title('Detected Blue Rectangle')
        plt.show()
    
    cap.release()

# Run the analysis
video_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
read_and_analyze_frame(video_path)