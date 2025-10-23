import cv2
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp
from scipy.stats import norm

class PoseEstimator:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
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

    def analyze(self, frame_number=170):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file at {self.video_path}")
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Set the video capture to the specific frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        ret, frame = cap.read()
        if not ret:
            print(f"Error: Could not read frame {frame_number}")
            return None

        dimensions = self.rectangle_detector.detect(frame)
        if dimensions:
            x, y, w, h = dimensions
            annotated_frame = frame.copy()
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f'Height: {h}px (135cm)', (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f'Width: {w}px (46cm)', (x, y - 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            pixel_size_cm = 135 / h
            pixel_spacing = int(50 / pixel_size_cm)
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

                if self.pose_detected and self.pose_detected_frames < 3:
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

                if shoulder_distance < pixel_spacing:
                    print(f"Human is within 0.5 meter of the blue object at frame {frame_number}")
                
                cv2.putText(annotated_frame, f'Shoulder_Distance: {shoulder_distance:.2f}', (x-5*w, 300),
                            cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 2)

                if self.pose_detected:
                    print(f"Frame {frame_number}: Pose detected and pose_detected_frames > 1")
                    self.draw_target_zone(annotated_frame, x, w, hip_y, knee_y)

            # Save the annotated frame
            cv2.imwrite(f"annotated_frame_{frame_number}.png", annotated_frame)

            # Display the annotated frame
            plt.figure(figsize=(10, 10))
            plt.imshow(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
            plt.title(f"Annotated Frame {frame_number}")
            plt.axis('off')
            plt.show()

        cap.release()

    def draw_target_zone(self, frame, x, w, hip_y, knee_y):
        if not self.hip_heights or not self.knee_heights:
            print("No hip or knee heights available.")
            return
        avg_hip_y = np.mean(self.hip_heights)
        avg_knee_y = np.mean(self.knee_heights)

        y_min = int(min(avg_knee_y, avg_hip_y))
        y_max = int(max(avg_knee_y, avg_hip_y))
        y_ave = int(np.mean([avg_hip_y, avg_knee_y]))

        print(f"Drawing target zone from y_min: {y_min} to y_max: {y_max}")
        print(f"Drawing average line at y_ave: {y_ave}")

        # Create an overlay
        overlay = frame.copy()
        output = frame.copy()

        # Draw the rectangle on the overlay
        cv2.rectangle(overlay, (x, y_min), (x + w, y_max), (0, 0, 255), -1)

        # Apply the overlay with opacity
        alpha = 0.2
        cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)

        # Draw the average line
        cv2.line(output, (x, y_ave), (x + w, y_ave), (10, 10, 255), 2)

        # Copy the output back to the original frame
        frame[:] = output

# Run the analysis for frame 200
video_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
output_path = "/Users/iMacPro/Documents/GitHub/TEST/pose-estimation-project/src/annotated_output_8_class.mp4"
analyzer = VideoAnalyzer(video_path, output_path, num_frames=300)
analyzer.analyze(frame_number=200)