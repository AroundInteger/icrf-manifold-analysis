import cv2
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp
from scipy.stats import norm




class PoseEstimator:
    def __init__(self, min_detection_confidence=0.55, min_tracking_confidence=0.5):
        self.pose = mp.solutions.pose.Pose(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence)
        self.mp_drawing = mp.solutions.drawing_utils

    def process_frame(self, frame):
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.pose.process(image_rgb)

    def draw_landmarks(self, frame, results):
        self.mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp.solutions.pose.POSE_CONNECTIONS,
            self.mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
            self.mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
        )

class BlueRectangleDetector:
    def __init__(self):
        self.lower_blue = np.array([100, 50, 100])
        self.upper_blue = np.array([140, 220, 220])
        self.kernel = np.ones((10, 10), np.uint8)

    def detect(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_blue, self.upper_blue)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            aspect_ratio = h / w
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

class FrameAnnotator:
    @staticmethod
    def draw_dashed_line(frame, start_point, end_point, color, thickness=1, dash_length=10):
        x1, y1 = start_point
        x2, y2 = end_point
        line_length = int(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
        for i in range(0, line_length, 2 * dash_length):
            start = (int(x1 + (x2 - x1) * i / line_length), int(y1 + (y2 - y1) * i / line_length))
            end = (int(x1 + (x2 - x1) * (i + dash_length) / line_length), int(y1 + (y2 - y1) * (i + dash_length) / line_length))
            cv2.line(frame, start, end, color, thickness)

    @staticmethod
    def annotate_frame_with_lines(frame, pixel_spacing):
        FrameAnnotator.draw_dashed_line(frame, (0, 1678), (3840, 1678), (0, 255, 255), 1)
        for i in range(-10, 11):
            x_pos = 2755 + i * pixel_spacing
            if 0 <= x_pos <= 3840:
                FrameAnnotator.draw_dashed_line(frame, (x_pos, 1678), (x_pos, 0), (0, 255, 255), 1)
        for i in range(1, 11):
            y_pos = 1678 - i * pixel_spacing
            if y_pos >= 0:
                FrameAnnotator.draw_dashed_line(frame, (0, y_pos), (3840, y_pos), (0, 255, 255), 1)
        return frame

class VideoAnalyzer:
    def __init__(self, video_path, output_path, num_frames=300):
        self.video_path = video_path
        self.output_path = output_path
        self.num_frames = num_frames
        self.pose_estimator = PoseEstimator()
        self.rectangle_detector = BlueRectangleDetector()
        self.shoulder_positions = []
        self.hip_positions = []
        self.knee_positions = []
        self.ankle_positions = []
        self.ankle_distances = []
        self.shoulder_distances = []
        self.hip_distances = []
        self.shoulder_speeds = []
        self.hip_speeds = []
        self.hip_heights = []
        self.knee_heights = []
        self.pose_detected = False
        self.pose_detected_frames = 0

    def analyze(self, start_frame=150):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file at {self.video_path}")
            return None
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, fps, (frame_width, frame_height))
        sum_x, sum_y, sum_w, sum_h = 0, 0, 0, 0
        frame_count = 0


        print(f"FPS: {fps}")
        print(f"Total number of frames: {total_frames}")


        # Set the video capture to start from the desired frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        for _ in range(10):
            ret, frame = cap.read()
            if not ret:
                break
            dimensions = self.rectangle_detector.detect(frame)
            if dimensions:
                x, y, w, h = dimensions
                sum_x += x
                sum_y += y
                sum_w += w
                sum_h += h
                frame_count += 1

        avg_x = sum_x // frame_count
        avg_y = sum_y // frame_count
        avg_w = sum_w // frame_count
        avg_h = sum_h // frame_count
        pixel_size_cm = 135 / avg_h
        pixel_spacing = int(50 / pixel_size_cm)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_count = 0



        while frame_count < self.num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            x, y, w, h = avg_x, avg_y, avg_w, avg_h
            annotated_frame = frame.copy()
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f'Height: {h}px (135cm)', (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f'Width: {w}px (46cm)', (x, y - 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            annotated_frame = FrameAnnotator.annotate_frame_with_lines(annotated_frame, pixel_spacing)
            results = self.pose_estimator.process_frame(frame)

            if results.pose_landmarks:
                self.pose_estimator.draw_landmarks(annotated_frame, results)
                right_shoulder = results.pose_landmarks.landmark[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER]
                right_hip = results.pose_landmarks.landmark[mp.solutions.pose.PoseLandmark.RIGHT_HIP]
                right_ankle = results.pose_landmarks.landmark[mp.solutions.pose.PoseLandmark.RIGHT_ANKLE]
                shoulder_x, shoulder_y = int(right_shoulder.x * frame.shape[1]), int(right_shoulder.y * frame.shape[0])
                hip_x, hip_y = int(right_hip.x * frame.shape[1]), int(right_hip.y * frame.shape[0])
                ankle_x, ankle_y = int(right_ankle.x * frame.shape[1]), int(right_ankle.y * frame.shape[0])
                right_knee = results.pose_landmarks.landmark[mp.solutions.pose.PoseLandmark.RIGHT_KNEE]
                knee_x, knee_y = int(right_knee.x * frame.shape[1]), int(right_knee.y * frame.shape[0])
                self.shoulder_positions.append((shoulder_x, shoulder_y))
                self.hip_positions.append((hip_x, hip_y))
                self.knee_positions.append((knee_x, knee_y))
                self.ankle_positions.append((ankle_x, ankle_y))

                if not self.pose_detected:
                    self.pose_detected = True
                    self.pose_detected_frames = 0

                if self.pose_detected and self.pose_detected_frames < 5:
                    self.hip_heights.append(hip_y)
                    self.knee_heights.append(knee_y)
                    self.pose_detected_frames += 1

                for i in range(1, len(self.shoulder_positions)):
                    cv2.line(annotated_frame, self.shoulder_positions[i-1], self.shoulder_positions[i], (245, 117, 66), 2)
                    cv2.line(annotated_frame, self.hip_positions[i-1], self.hip_positions[i], (245, 66, 230), 2)
                    cv2.line(annotated_frame, self.knee_positions[i-1], self.knee_positions[i], (66, 245, 66), 2)
                    cv2.line(annotated_frame, self.ankle_positions[i-1], self.ankle_positions[i], (66, 245, 230), 2)

                cv2.circle(annotated_frame, (shoulder_x, shoulder_y), 5, (245, 117, 66), -1)
                cv2.circle(annotated_frame, (hip_x, hip_y), 5, (245, 66, 230), -1)
                cv2.circle(annotated_frame, (knee_x, knee_y), 5, (66, 245, 66), -1)
                cv2.circle(annotated_frame, (ankle_x, ankle_y), 5, (66, 245, 230), -1)
                cv2.circle(annotated_frame, (x + w // 2, shoulder_y), 20, (245, 117, 66), -1)
                cv2.circle(annotated_frame, (x + w // 2, hip_y), 20, (245, 66, 230), -1)
                cv2.circle(annotated_frame, (x + w // 2, knee_y), 20, (66, 245, 66), -1)
                cv2.circle(annotated_frame, (x + w // 2, ankle_y), 20, (66, 245, 230), -1)

                ankle_distance = np.sqrt((ankle_x - 2755)**2 + (ankle_y - 1678)**2)
                self.ankle_distances.append(ankle_distance)
                shoulder_distance = np.sqrt((shoulder_x - 2755)**2 + (shoulder_y - 1678)**2)
                self.shoulder_distances.append(shoulder_distance)
                hip_distance = np.sqrt((hip_x - 2755)**2 + (hip_y - 1678)**2)
                self.hip_distances.append(hip_distance)
                shoulder_distance = np.abs(shoulder_x - (x + w // 2))
                distance_in_meters = shoulder_distance * pixel_size_cm / 100

                if distance_in_meters < 0.05:
                    print(f"Human is within {distance_in_meters} metres of the Tackle Bag  at frame {frame_count + 1}")
                    break

                cv2.putText(annotated_frame, f'Shoulder Distance (m): {distance_in_meters:.2f}', (x-6*w, 300),
                            cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 3)
                if self.pose_detected and self.pose_detected_frames > 2:
                    #print(f"Frame {start_frame+frame_count}: Pose detected and pose_detected_frames > 1")
                    self.draw_target_zone(annotated_frame, x, w, hip_y, knee_y, results.pose_landmarks.landmark)

                #if self.pose_detected:
                 #   print(f"Frame {frame_count}: Pose detected and pose_detected_frames > 1")
                  #  cv2.imwrite(f"frame_{frame_count}.png", annotated_frame)
                   # self.draw_target_zone(annotated_frame, x, w, hip_y, knee_y)

            out.write(annotated_frame)
            frame_count += 1

        cap.release()
        out.release()
        self.pose_estimator.pose.close()
        self.calculate_speeds(fps)
        self.plot_results()
    
    def estimate_sternum_position_improved(self, landmarks, vertical_offset=0.1):
        """
        Estimates the sternum position with improved height estimation.

        Args:
            landmarks: MediaPipe pose landmarks.
            vertical_offset: Normalized vertical offset from the intersection point.

        Returns:
            Estimated sternum position (x, y, z), or None if landmarks are invalid.
        """

        if landmarks is None or len(landmarks) < 17:  # Check for shoulders and hips
            return None

        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_hip = landmarks[23]
        right_hip = landmarks[24]

        if not (left_shoulder and right_shoulder and left_hip and right_hip):
            return None

        ls = np.array([left_shoulder.x, left_shoulder.y, left_shoulder.z])
        rs = np.array([right_shoulder.x, right_shoulder.y, right_shoulder.z])
        lh = np.array([left_hip.x, left_hip.y, left_hip.z])
        rh = np.array([right_hip.x, right_hip.y, right_hip.z])

        # Calculate line intersection (simplified 2D for x and y)
        def line_intersection(line1, line2):
            xdiff = (line1[0][0] - line1[1][0], line2[0][0] - line2[1][0])
            ydiff = (line1[0][1] - line1[1][1], line2[0][1] - line2[1][1])

            def det(a, b):
                return a[0] * b[1] - a[1] * b[0]

            div = det(xdiff, ydiff)
            if div == 0:
                return None  # Lines don't intersect

            d = (det(*line1), det(*line2))
            x = det(d, xdiff) / div
            y = det(d, ydiff) / div
            return x, y

        intersection = line_intersection(((rh[0], rh[1]), (ls[0], ls[1])),
                                          ((lh[0], lh[1]), (rs[0], rs[1])))

        if intersection is None:
            #Fallback to simple midpoint if intersection fails.
            sternum_position = (ls + rs) / 2.0
            return sternum_position

        intersection_x, intersection_y = intersection
        intersection_z = (ls[2] + rs[2] + lh[2] + rh[2]) / 4 #average z value.

        # Apply vertical offset
        sternum_position = np.array([intersection_x, intersection_y - vertical_offset, intersection_z])

        return sternum_position

    def draw_target_zone(self, frame, x, w, hip_y, knee_y, landmarks):
        if not self.hip_heights or not self.knee_heights:
            print("No hip or knee heights available.")
            return
    
        avg_hip_y = np.mean(self.hip_heights)
        avg_knee_y = np.mean(self.knee_heights)
    
        y_min = int(min(avg_knee_y, avg_hip_y))
        y_max = int(max(avg_knee_y, avg_hip_y))
    
        y_ave = int(np.mean([avg_hip_y, avg_knee_y]))
        y_std = 1.3 * np.abs(y_max - y_min) / 6
    
        # Create an overlay
        overlay = frame.copy()
        output = frame.copy()
    
        # Draw rectangles with varying colors and opacities for shoulder ND
        cv2.rectangle(overlay, (x, int(y_ave - 1 * y_std)), (x + w, int(y_ave + 1 * y_std)), (0, 255, 50), -1)
        alpha = 0.3        
        cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)
    
        cv2.rectangle(overlay, (x, int(y_ave - 1 * y_std)), (x + w, int(y_ave - 2 * y_std)), (0, 165, 225), -1)
        cv2.rectangle(overlay, (x, int(y_ave + 1 * y_std)), (x + w, int(y_ave + 2 * y_std)), (0, 165, 225), -1)
        alpha = 0.2        
        cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)
    
        cv2.rectangle(overlay, (x, int(y_ave - 2 * y_std)), (x + w, int(y_ave - 3 * y_std)), (0, 0, 225), -1)
        cv2.rectangle(overlay, (x, int(y_ave + 2 * y_std)), (x + w, int(y_ave + 3 * y_std)), (0, 0, 225), -1)
        alpha = 0.2
        cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)
    
        # Draw the average line for shoulder ND
        cv2.line(output, (x, y_ave), (x + w, y_ave), (10, 10, 255), 2)
    
        # Draw normal distribution lines for shoulder ND
        for y in range(int(y_ave - 3 * y_std), int(y_ave + 3 * y_std)):
            color = (10, 10, 255)
            x_norm = norm.pdf(y, loc=y_ave, scale=y_std)
            x_norm = int(-x_norm / norm.pdf(y_ave, loc=y_ave, scale=y_std) * w)
            cv2.line(output, (x + x_norm + w, y), (x + x_norm + w, y), color, 2)
    
        # Calculate the score based on shoulder position
        shoulder_y = self.shoulder_positions[-1][1]  # Get the latest shoulder position
        distance_from_mean = abs(shoulder_y - y_ave)
        score = max(0, 100 - (distance_from_mean / (3 * y_std)) * 100)  # Score out of 100
    
        # Display the score on the frame
        cv2.putText(output, f'Score: {score:.2f}', (x, y_ave - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
        # Estimate sternum position
        if self.pose_detected and self.pose_detected_frames < 5:
            sternum_position = self.estimate_sternum_position_improved(landmarks)
            if sternum_position is not None:
                self.sternum_position = sternum_position
                self.pose_detected_frames += 1
    
        if self.pose_detected_frames >= 5 and hasattr(self, 'sternum_position'):
            sternum_x, sternum_y, _ = self.sternum_position
            sternum_y = int(sternum_y * frame.shape[0])  # Convert normalized y to pixel y
            # Adjust the height of the sternum by a fixed number of pixels
            fixed_pixel_adjustment = 300  # Change this value to the desired number of pixels
            sternum_y += fixed_pixel_adjustment
    
            # Draw rectangles with varying colors and opacities for sternum ND
            cv2.rectangle(overlay, (x, int(sternum_y - 1 * y_std)), (x + w, int(sternum_y + 1 * y_std)), (255, 0, 50), -1)
            alpha = 0.3        
            cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)
    
            cv2.rectangle(overlay, (x, int(sternum_y - 1 * y_std)), (x + w, int(sternum_y - 2 * y_std)), (225, 165, 0), -1)
            cv2.rectangle(overlay, (x, int(sternum_y + 1 * y_std)), (x + w, int(sternum_y + 2 * y_std)), (225, 165, 0), -1)
            alpha = 0.2        
            cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)
    
            cv2.rectangle(overlay, (x, int(sternum_y - 2 * y_std)), (x + w, int(sternum_y - 3 * y_std)), (225, 0, 0), -1)
            cv2.rectangle(overlay, (x, int(sternum_y + 2 * y_std)), (x + w, int(sternum_y + 3 * y_std)), (225, 0, 0), -1)
            alpha = 0.2
            cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)
    
            # Draw the average line for sternum ND
            cv2.line(output, (x, sternum_y), (x + w, sternum_y), (255, 10, 10), 2)
    
            # Draw normal distribution lines for sternum ND
            for y in range(int(sternum_y - 3 * y_std), int(sternum_y + 3 * y_std)):
                color = (255, 10, 10)
                x_norm = norm.pdf(y, loc=sternum_y, scale=y_std)
                x_norm = int(-x_norm / norm.pdf(sternum_y, loc=sternum_y, scale=y_std) * w)
                cv2.line(output, (x + x_norm + w, y), (x + x_norm + w, y), color, 2)
    
            # Calculate the score based on sternum position
            distance_from_sternum_mean = abs(shoulder_y - sternum_y)
            sternum_score = max(0, 100 - (distance_from_sternum_mean / (3 * y_std)) * 100)  # Score out of 100
    
            # Display the sternum score on the frame
            cv2.putText(output, f'Sternum Score: {sternum_score:.2f}', (x, sternum_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
        # Copy the output back to the original frame
        frame[:] = output

    def calculate_speeds(self, fps):
        for i in range(1, len(self.shoulder_positions)):
            shoulder_speed = np.sqrt((self.shoulder_positions[i][0] - self.shoulder_positions[i-1][0])**2 + 
                                    (self.shoulder_positions[i][1] - self.shoulder_positions[i-1][1])**2) * fps
            hip_speed = np.sqrt((self.hip_positions[i][0] - self.hip_positions[i-1][0])**2 + 
                                (self.hip_positions[i][1] - self.hip_positions[i-1][1])**2) * fps
            self.shoulder_speeds.append(shoulder_speed)
            self.hip_speeds.append(hip_speed)

    def plot_results(self):
        plt.figure(figsize=(15, 10))
        shoulder_positions = np.array(self.shoulder_positions)
        hip_positions = np.array(self.hip_positions)
        plt.plot(shoulder_positions[:, 0], shoulder_positions[:, 1], label='Right Shoulder')
        plt.plot(hip_positions[:, 0], hip_positions[:, 1], label='Right Hip')
        plt.xlabel('X Position (pixels)')
        plt.ylabel('Y Position (pixels)')
        plt.title('Relative Positions of Right Shoulder and Right Hip')
        plt.legend()
        plt.gca().invert_yaxis()
        plt.show()

        plt.figure(figsize=(15, 10))
        plt.plot(self.shoulder_speeds, label='Right Shoulder Speed')
        plt.plot(self.hip_speeds, label='Right Hip Speed')
        plt.xlabel('Frame')
        plt.ylabel('Speed (pixels/second)')
        plt.title('Speed of Right Shoulder and Right Hip')
        plt.legend()
        plt.show()

        plt.figure(figsize=(15, 10))
        plt.plot(self.ankle_distances, label='Right Ankle Distance')
        plt.plot(self.shoulder_distances, label='Right Shoulder Distance')
        plt.plot(self.hip_distances, label='Right Hip Distance')
        plt.xlabel('Frame')
        plt.ylabel('Distance (pixels)')
        plt.title('Distances from Point (2755, 1678)')
        plt.legend()
        plt.show()

# Run the analysis
video_path =  "/Users/rowanbrown/Library/Mobile Documents/com~apple~CloudDocs/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
output_path = "/Users/rowanbrown/Library/Mobile Documents/com~apple~CloudDocs/Documents/GitHub/TEST/pose-estimation-project/src/annotated_output_11_class.mp4"
analyzer = VideoAnalyzer(video_path, output_path, num_frames=300)
analyzer.analyze(start_frame=200)