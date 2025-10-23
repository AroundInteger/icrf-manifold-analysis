import cv2
import numpy as np
import mediapipe as mp

def nothing(x):
    pass

def filter_contours_by_aspect_ratio(contours, target_ratio=0.33, tolerance=0.1, min_height=300):
    """Filter contours based on aspect ratio with tolerance and minimum height."""
    filtered_contours = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h == 0:  # Avoid division by zero
            continue
        current_ratio = w / h
        # Check if both ratio and height criteria are met
        if abs(current_ratio - target_ratio) <= tolerance and h >= min_height:
            filtered_contours.append(contour)
    return filtered_contours

def calculate_color_coverage(mask, x, y, w, h):
    """Calculate the percentage of pixels within the bounding box that match the color range."""
    roi = mask[y:y+h, x:x+w]
    total_pixels = w * h
    matching_pixels = np.sum(roi == 255)  # Count white pixels in the mask
    coverage = (matching_pixels / total_pixels) * 100 if total_pixels > 0 else 0
    return coverage

def get_first_pose_frame(video_path):
    """Get the first frame where a pose is detected."""
    print("\nLooking for first frame with pose detection...")
    
    # Initialize pose detector
    pose = mp.solutions.pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    pose_frame = None
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        # Convert to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)
        
        if results.pose_landmarks:
            pose_frame = frame.copy()
            print(f"✓ Found pose in frame {frame_count}")
            break
            
    cap.release()
    pose.close()
    
    if pose_frame is None:
        raise RuntimeError("No pose detected in video")
        
    return pose_frame

def analyze_color(video_path):
    # Get first frame with pose detection
    try:
        frame = get_first_pose_frame(video_path)
    except Exception as e:
        print(f"Error: {str(e)}")
        print("Falling back to first frame of video")
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        if not ret:
            print("Error reading video")
            return
        cap.release()

    # Create window for trackbars
    cv2.namedWindow('HSV Trackbars')
    cv2.createTrackbar('H Lower', 'HSV Trackbars', 50, 179, nothing)
    cv2.createTrackbar('S Lower', 'HSV Trackbars', 230, 255, nothing)
    cv2.createTrackbar('V Lower', 'HSV Trackbars', 145, 255, nothing)
    cv2.createTrackbar('H Upper', 'HSV Trackbars', 80, 179, nothing)
    cv2.createTrackbar('S Upper', 'HSV Trackbars', 255, 255, nothing)
    cv2.createTrackbar('V Upper', 'HSV Trackbars', 185, 255, nothing)
    cv2.createTrackbar('Ratio Tolerance %', 'HSV Trackbars', 10, 50, nothing)  # 10% default tolerance
    cv2.createTrackbar('Min Height', 'HSV Trackbars', 300, 1000, nothing)  # Minimum height in pixels
    cv2.createTrackbar('Min Coverage %', 'HSV Trackbars', 50, 100, nothing)  # Minimum color coverage

    print("\nInstructions:")
    print("1. Use the trackbars to adjust HSV ranges")
    print("2. The mask window shows what is being detected")
    print("3. Adjust until the tackle bag is clearly visible in white")
    print("4. Use 'Ratio Tolerance' to adjust how strictly to enforce the 0.33 aspect ratio")
    print("5. Use 'Min Height' to set minimum height requirement")
    print("6. Use 'Min Coverage %' to set minimum color coverage required")
    print("7. Press 'q' to quit and save the values")
    print("8. Click on the original image to see HSV values at that point\n")

    # Mouse callback function
    def show_hsv_values(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            print(f"HSV values at point ({x}, {y}): {hsv[y, x]}")

    cv2.namedWindow('Original')
    cv2.setMouseCallback('Original', show_hsv_values)

    while True:
        # Get current positions of trackbars
        h_low = cv2.getTrackbarPos('H Lower', 'HSV Trackbars')
        s_low = cv2.getTrackbarPos('S Lower', 'HSV Trackbars')
        v_low = cv2.getTrackbarPos('V Lower', 'HSV Trackbars')
        h_high = cv2.getTrackbarPos('H Upper', 'HSV Trackbars')
        s_high = cv2.getTrackbarPos('S Upper', 'HSV Trackbars')
        v_high = cv2.getTrackbarPos('V Upper', 'HSV Trackbars')
        ratio_tolerance = cv2.getTrackbarPos('Ratio Tolerance %', 'HSV Trackbars') / 100.0
        min_height = cv2.getTrackbarPos('Min Height', 'HSV Trackbars')
        min_coverage = cv2.getTrackbarPos('Min Coverage %', 'HSV Trackbars')

        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Create mask
        lower_bound = np.array([h_low, s_low, v_low])
        upper_bound = np.array([h_high, s_high, v_high])
        mask = cv2.inRange(hsv, lower_bound, upper_bound)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by aspect ratio and minimum height
        filtered_contours = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if h == 0:  # Avoid division by zero
                continue
                
            current_ratio = w / h
            # Check all criteria
            if abs(current_ratio - 0.33) <= ratio_tolerance and h >= min_height:
                coverage = calculate_color_coverage(mask, x, y, w, h)
                if coverage >= min_coverage:
                    filtered_contours.append(contour)
        
        # Create visualization
        result = frame.copy()
        cv2.drawContours(result, filtered_contours, -1, (0, 255, 0), 2)
        
        # Draw rectangles and information for filtered contours
        for contour in filtered_contours:
            x, y, w, h = cv2.boundingRect(contour)
            ratio = w / h
            coverage = calculate_color_coverage(mask, x, y, w, h)
            
            cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)
            # Display aspect ratio and coverage
            cv2.putText(result, f'Ratio: {ratio:.2f}', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(result, f'Coverage: {coverage:.1f}%', (x, y-30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(result, f'Height: {h}px', (x, y-50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Display windows
        cv2.imshow('Original', frame)
        cv2.imshow('Mask', mask)
        cv2.imshow('Result with Filters', result)

        # Break on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nSelected HSV Ranges:")
            print(f"Lower: [{h_low}, {s_low}, {v_low}]")
            print(f"Upper: [{h_high}, {s_high}, {v_high}]")
            if filtered_contours:
                print("\nDetected rectangles meeting criteria:")
                for contour in filtered_contours:
                    x, y, w, h = cv2.boundingRect(contour)
                    coverage = calculate_color_coverage(mask, x, y, w, h)
                    print(f"Width: {w}px, Height: {h}px, Ratio: {w/h:.3f}, Coverage: {coverage:.1f}%")
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    #video_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/video cut 1.mp4"
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    #output_path = "/Users/rowanbrown/Library/Mobile Documents/com~apple~CloudDocs/Documents/GitHub/TackleTekAI/videos/prototype 4/video cut 1a.mp4"


    analyze_color(video_path) 