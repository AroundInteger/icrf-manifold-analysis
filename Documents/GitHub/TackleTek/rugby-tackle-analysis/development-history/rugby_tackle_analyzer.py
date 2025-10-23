import cv2
import numpy as np
import mediapipe as mp
from scipy.spatial import distance
import os
import sys

print("=== Script Starting ===")
print(f"Python version: {sys.version}")
print(f"OpenCV version: {cv2.__version__}")
print(f"Mediapipe version: {mp.__version__}")

class RugbyTackleAnalyzer:
    def __init__(self, video_path, output_path):
        try:
            print("\n=== Video Loading Diagnostics ===")
            print(f"Attempting to load video from: {video_path}")
            print(f"Current working directory: {os.getcwd()}")
            
            # Use the passed parameters instead of hardcoded values
            self.video_path = video_path
            self.output_path = output_path
            
            # Verify input video exists and is readable
            if not os.path.exists(video_path):
                print(f"ERROR: File does not exist at path: {video_path}")
                print(f"Absolute path attempted: {os.path.abspath(video_path)}")
                raise FileNotFoundError(f"Input video not found: {video_path}")
            else:
                print(f"✓ File exists at path: {video_path}")
                print(f"File size: {os.path.getsize(video_path)} bytes")
            
            # Test video can be opened
            print("\nAttempting to open video file...")
            test_cap = cv2.VideoCapture(video_path)
            if not test_cap.isOpened():
                print("ERROR: OpenCV could not open the video file")
                raise RuntimeError(f"Cannot open video file: {video_path}")
            else:
                print("✓ Successfully opened video file")
            
            # Get and print video properties
            self.frame_width = int(test_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(test_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = int(test_cap.get(cv2.CAP_PROP_FPS))
            self.total_frames = int(test_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            print("\nVideo Properties:")
            print(f"Resolution: {self.frame_width}x{self.frame_height}")
            print(f"FPS: {self.fps}")
            print(f"Total Frames: {self.total_frames}")
            print(f"Duration: {self.total_frames/self.fps:.2f} seconds")
            print(f"Video format: {os.path.splitext(video_path)[1]}")
            
            # Read first frame to verify video is readable
            print("\nAttempting to read first frame...")
            ret, first_frame = test_cap.read()
            if not ret or first_frame is None:
                print("ERROR: Could not read the first frame")
                test_cap.release()
                raise RuntimeError(f"Cannot read frames from video: {video_path}")
            else:
                print("✓ Successfully read first frame")
                print(f"Frame shape: {first_frame.shape}")
            
            test_cap.release()
            print("✓ Test video capture released")
            
            # Initialize pose estimator
            print("\nInitializing pose estimator...")
            self.pose_estimator = mp.solutions.pose
            self.pose = self.pose_estimator.Pose(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.mp_drawing = mp.solutions.drawing_utils
            print("✓ Pose estimator initialized")
            
            # Define green color range for tackle bag detection
            self.lower_green = np.array([33, 209, 83])  # From color picker
            self.upper_green = np.array([80, 255, 216])  # From color picker
            
            # Tackle scoring parameters
            self.ideal_hip_height = 0.3  # Relative to frame height
            self.ideal_shoulder_height = 0.4  # Relative to frame height
            self.ideal_leg_angle = 90  # Degrees between hip and knee
            
            # Add tracking variables for tackle bag detection
            self.pose_detected = False
            self.tackle_bag_history = []
            self.history_size = 5  # Number of frames to average
            self.detection_frames_remaining = 5  # Number of frames to attempt detection
            self.manual_roi = None  # Store manually selected ROI
            
            # Detection parameters from color picker analysis
            self.target_ratio = 0.33
            self.ratio_tolerance = 0.1
            self.min_height = 300
            self.min_coverage = 70  # Minimum color coverage percentage
            
            print("\n=== Initialization complete ===")
            print("Ready to analyze video.")
            print("===============================\n")
        except Exception as e:
            print(f"\nERROR during initialization: {str(e)}")
            print("\nFull error details:")
            import traceback
            traceback.print_exc()
            raise

    def calculate_color_coverage(self, mask, x, y, w, h):
        """Calculate the percentage of pixels within the bounding box that match the color range."""
        roi = mask[y:y+h, x:x+w]
        total_pixels = w * h
        matching_pixels = np.sum(roi == 255)  # Count white pixels in the mask
        coverage = (matching_pixels / total_pixels) * 100 if total_pixels > 0 else 0
        return coverage

    def detect_tackle_bag(self, frame):
        """Detect tackle bag in frame with detailed debugging information."""
        # Convert to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask for green color
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        
        # Apply morphological operations to close gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))  # Adjust size based on fold width
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # Close operation fills small gaps
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # Open operation removes small noise
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Debug information
        debug_info = []
        filtered_contours = []
        
        if contours:
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if h == 0:  # Avoid division by zero
                    continue
                    
                current_ratio = w / h
                coverage = self.calculate_color_coverage(mask, x, y, w, h)
                
                # Collect debug info for this contour
                info = {
                    'x': x, 'y': y, 'w': w, 'h': h,
                    'ratio': current_ratio,
                    'coverage': coverage,
                    'status': []
                }
                
                # Check each criterion and note failures
                if h < self.min_height:
                    info['status'].append(f'Height {h} < min {self.min_height}')
                if abs(current_ratio - self.target_ratio) > self.ratio_tolerance:
                    info['status'].append(f'Ratio {current_ratio:.2f} not in {self.target_ratio:.2f}±{self.ratio_tolerance:.2f}')
                if coverage < self.min_coverage:
                    info['status'].append(f'Coverage {coverage:.1f}% < min {self.min_coverage}%')
                
                # If all criteria are met
                if (abs(current_ratio - self.target_ratio) <= self.ratio_tolerance and 
                    h >= self.min_height and coverage >= self.min_coverage):
                    filtered_contours.append((x, y, w, h, coverage))
                    info['status'].append('ACCEPTED')
                
                debug_info.append(info)
            
            # Sort debug info by area for display
            debug_info.sort(key=lambda x: x['w'] * x['h'], reverse=True)
            
            # Store debug info for display
            self.last_debug_info = debug_info
            
            # Return all valid detections, sorted by size
            if filtered_contours:
                return sorted(filtered_contours, key=lambda r: r[2] * r[3], reverse=True)
        
        self.last_debug_info = debug_info
        return None

    def draw_debug_info(self, frame):
        """Draw debug information about contour filtering on the frame."""
        if not hasattr(self, 'last_debug_info') or not self.last_debug_info:
            return frame
        
        debug_frame = frame.copy()
        y_offset = 100  # Start position for text
        
        # Draw debug header
        cv2.putText(debug_frame, "Tackle Bag Detection Debug:", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y_offset += 30
        
        # Draw criteria
        cv2.putText(debug_frame, f"Criteria: Ratio={self.target_ratio:.2f}±{self.ratio_tolerance:.2f}, "
                   f"Min Height={self.min_height}, Min Coverage={self.min_coverage}%",
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y_offset += 30
        
        # Draw information for each contour
        for i, info in enumerate(self.last_debug_info[:5]):  # Show top 5 largest contours
            # Draw rectangle around the contour
            color = (0, 255, 0) if 'ACCEPTED' in info['status'] else (0, 0, 255)
            cv2.rectangle(debug_frame, (info['x'], info['y']),
                        (info['x'] + info['w'], info['y'] + info['h']), color, 1)
            
            # Draw contour number
            cv2.putText(debug_frame, str(i+1), (info['x'], info['y'] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw contour information
            text = f"{i+1}: {info['w']}x{info['h']}px, Ratio={info['ratio']:.2f}, Coverage={info['coverage']:.1f}%"
            cv2.putText(debug_frame, text, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
            y_offset += 20
            
            # Draw status messages
            for status in info['status']:
                cv2.putText(debug_frame, f"   {status}", (20, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                y_offset += 20
            
            y_offset += 10  # Add space between contours
            
        return debug_frame

    def calculate_tackle_score(self, landmarks, frame_height):
        if not landmarks:
            return 0, "No pose detected"
            
        # Get key points
        left_hip = landmarks.landmark[self.pose_estimator.PoseLandmark.LEFT_HIP]
        right_hip = landmarks.landmark[self.pose_estimator.PoseLandmark.RIGHT_HIP]
        left_knee = landmarks.landmark[self.pose_estimator.PoseLandmark.LEFT_KNEE]
        right_knee = landmarks.landmark[self.pose_estimator.PoseLandmark.RIGHT_KNEE]
        left_shoulder = landmarks.landmark[self.pose_estimator.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks.landmark[self.pose_estimator.PoseLandmark.RIGHT_SHOULDER]
        
        # Calculate hip height (average of left and right)
        hip_height = (left_hip.y + right_hip.y) / 2 * frame_height
        shoulder_height = (left_shoulder.y + right_shoulder.y) / 2 * frame_height
        
        # Calculate leg angles
        def calculate_angle(p1, p2, p3):
            v1 = np.array([p1.x - p2.x, p1.y - p2.y])
            v2 = np.array([p3.x - p2.x, p3.y - p2.y])
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            return np.degrees(angle)
        
        left_leg_angle = calculate_angle(left_hip, left_knee, 
                                      landmarks.landmark[self.pose_estimator.PoseLandmark.LEFT_ANKLE])
        right_leg_angle = calculate_angle(right_hip, right_knee,
                                       landmarks.landmark[self.pose_estimator.PoseLandmark.RIGHT_ANKLE])
        
        # Score components
        hip_height_score = 1 - abs(hip_height - (self.ideal_hip_height * frame_height)) / frame_height
        shoulder_height_score = 1 - abs(shoulder_height - (self.ideal_shoulder_height * frame_height)) / frame_height
        leg_angle_score = 1 - min(abs(left_leg_angle - self.ideal_leg_angle),
                                abs(right_leg_angle - self.ideal_leg_angle)) / 90
        
        # Calculate overall score (0-100)
        total_score = (hip_height_score + shoulder_height_score + leg_angle_score) / 3 * 100
        
        # Generate feedback
        feedback = []
        if hip_height_score < 0.7:
            feedback.append("Hip height needs adjustment")
        if shoulder_height_score < 0.7:
            feedback.append("Shoulder height needs adjustment")
        if leg_angle_score < 0.7:
            feedback.append("Leg angle needs adjustment")
            
        feedback_text = " | ".join(feedback) if feedback else "Good form!"
        
        return total_score, feedback_text

    def average_tackle_bag_bounds(self):
        """Calculate average tackle bag boundaries from history."""
        if not self.tackle_bag_history:
            return None
            
        # Filter out None values from history
        valid_detections = [x for x in self.tackle_bag_history if x is not None]
        if not valid_detections:
            return None
            
        # Calculate average position and dimensions
        avg_x = sum(x[0] for x in valid_detections) / len(valid_detections)
        avg_y = sum(x[1] for x in valid_detections) / len(valid_detections)
        avg_w = sum(x[2] for x in valid_detections) / len(valid_detections)
        avg_h = sum(x[3] for x in valid_detections) / len(valid_detections)
        
        return (int(avg_x), int(avg_y), int(avg_w), int(avg_h))

    def select_roi(self, frame):
        """Allow manual selection of tackle bag ROI."""
        print("\nAutomatic detection failed. Please draw the tackle bag boundary:")
        print("1. Click and drag to draw a rectangle around the tackle bag")
        print("2. Press ENTER to confirm or 'c' to cancel and try again")
        
        # Create a window for ROI selection
        cv2.namedWindow('Select Tackle Bag ROI')
        roi = cv2.selectROI('Select Tackle Bag ROI', frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow('Select Tackle Bag ROI')
        
        if roi[2] > 0 and roi[3] > 0:  # If valid ROI selected (width and height > 0)
            x, y, w, h = roi
            # Verify aspect ratio is reasonable
            ratio = w / h if h != 0 else 0
            print(f"\nSelected ROI - Width: {w}px, Height: {h}px, Ratio: {ratio:.2f}")
            return roi
        return None

    def analyze(self):
        print(f"\nStarting analysis of: {self.video_path}")
        print(f"Output will be saved to: {self.output_path}")
        
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError("Error: Could not open video file")
        
        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(self.output_path)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")
        
        # Try different codecs for macOS compatibility
        try:
            fourcc = cv2.VideoWriter_fourcc(*'avc1')  # H.264 codec
            print("Using avc1 codec")
        except:
            try:
                fourcc = cv2.VideoWriter_fourcc(*'H264')
                print("Using H264 codec")
            except:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Fallback
                print("Using mp4v codec (fallback)")
        
        out = cv2.VideoWriter(self.output_path, fourcc, self.fps, (self.frame_width, self.frame_height))
        if not out.isOpened():
            raise RuntimeError(f"Error: Could not create output video file: {self.output_path}")
        
        frame_count = 0
        last_progress = 0
        current_tackle_bag = None
        detection_active = False
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            progress = (frame_count / self.total_frames) * 100
            
            # Print progress every 5%
            if int(progress) > last_progress and int(progress) % 5 == 0:
                print(f"Progress: {int(progress)}% ({frame_count}/{self.total_frames} frames)")
                last_progress = int(progress)
            
            # Create a copy of the frame for display
            display_frame = frame.copy()
            
            # Detect pose first
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)
            
            if results.pose_landmarks:
                # Pose detected, start detection if not already started
                if not self.pose_detected:
                    print("Pose detected, starting tackle bag detection")
                    self.pose_detected = True
                    self.tackle_bag_history.clear()
                    self.detection_frames_remaining = 5
                    detection_active = True
                    self.manual_roi = None  # Reset manual ROI
                
                # Only attempt detection if we're in the detection window
                if detection_active and self.detection_frames_remaining > 0:
                    detections = self.detect_tackle_bag(frame)
                    if detections:
                        if len(detections) > 1:
                            # Multiple detections found, calculate average
                            avg_x = int(sum(d[0] for d in detections) / len(detections))
                            avg_y = int(sum(d[1] for d in detections) / len(detections))
                            avg_w = int(sum(d[2] for d in detections) / len(detections))
                            avg_h = int(sum(d[3] for d in detections) / len(detections))
                            avg_coverage = sum(d[4] for d in detections) / len(detections)
                            current_tackle_bag = (avg_x, avg_y, avg_w, avg_h)
                        else:
                            # Single detection, use the first one
                            current_tackle_bag = detections[0][:4]
                        
                        self.tackle_bag_history.append(current_tackle_bag)
                        
                    self.detection_frames_remaining -= 1
                    
                    # If this is the last detection frame and we don't have enough detections
                    if self.detection_frames_remaining == 0 and len(self.tackle_bag_history) < 3:
                        print("\nAutomatic detection failed to find tackle bag consistently.")
                        self.manual_roi = self.select_roi(frame)
                        if self.manual_roi:
                            print("Manual ROI selected successfully")
                            detection_active = False
                        else:
                            print("Manual selection cancelled, will use any automatic detections found")
                
                # Draw either the averaged detection or manual ROI
                if self.manual_roi:
                    x, y, w, h = self.manual_roi
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 0, 255), 2)  # Red for manual
                    ratio = w / h
                    cv2.putText(display_frame, f'Manual ROI (Ratio: {ratio:.2f})', (x, y-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                elif self.tackle_bag_history:
                    avg_tackle_bag = self.average_tackle_bag_bounds()
                    if avg_tackle_bag:
                        x, y, w, h = avg_tackle_bag
                        cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)  # Green for automatic
                        ratio = w / h
                        coverage = self.calculate_color_coverage(
                            cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), 
                                      self.lower_green, self.upper_green),
                            x, y, w, h
                        )
                        
                        # Show number of detections being averaged
                        num_detections = len(self.tackle_bag_history)
                        cv2.putText(display_frame, 
                                  f'Auto (Ratio: {ratio:.2f}, Coverage: {coverage:.1f}%, Avg of {num_detections})', 
                                  (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        # If we have multiple detections in the current frame, show them all
                        if detection_active and detections and len(detections) > 1:
                            for i, det in enumerate(detections[1:], 1):  # Skip the first one (already shown in green)
                                dx, dy, dw, dh = det[:4]
                                cv2.rectangle(display_frame, (dx, dy), (dx+dw, dy+dh), (255, 255, 0), 1)  # Yellow for additional detections
                
                # Draw pose landmarks
                self.mp_drawing.draw_landmarks(
                    display_frame, results.pose_landmarks, self.pose_estimator.POSE_CONNECTIONS)
                
                # Calculate and display tackle score
                score, feedback = self.calculate_tackle_score(results.pose_landmarks, self.frame_height)
                cv2.putText(display_frame, f"Score: {score:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(display_frame, feedback, (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Draw debug information
                if detection_active:
                    display_frame = self.draw_debug_info(display_frame)
            else:
                # Reset tracking if pose is lost
                if self.pose_detected:
                    print("Pose lost, resetting tackle bag tracking")
                    self.pose_detected = False
                    detection_active = False
                    if not self.manual_roi:  # Only clear history if we don't have manual ROI
                        self.tackle_bag_history.clear()
            
            # Write the annotated frame
            out.write(display_frame)
            
            # Display frame
            cv2.imshow('Rugby Tackle Analysis', display_frame)
            
            # Break if 'q' is pressed
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Processing interrupted by user")
                break
        
        # Clean up
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        print(f"Processing complete. Processed {frame_count} frames.")
        print(f"Output video saved to: {self.output_path}")
        
        # Verify the output file was created
        if os.path.exists(self.output_path):
            print(f"Output file size: {os.path.getsize(self.output_path)} bytes")
        else:
            print("Warning: Output file was not created successfully") 