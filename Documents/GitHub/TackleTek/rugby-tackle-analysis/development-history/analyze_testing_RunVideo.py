import cv2
import numpy as np
import mediapipe as mp
from frame_annotator import FrameAnnotator
import matplotlib.pyplot as plt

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

    if frame_count == 0:
        print("No frames processed for rectangle detection.")
        return None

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

            cv2.putText(annotated_frame, f'Shoulder Distance (m): {distance_in_meters:.2f}', (x-6*w, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 3)
            if self.pose_detected and self.pose_detected_frames >= 5:
                self.draw_target_zone(annotated_frame, x, w, hip_y, knee_y, results.pose_landmarks.landmark)

            # Check if the player's right shoulder hits the tackle bag
            if shoulder_x >= self.rectangle_detector.TB_lhs:
                print(f"Player's right shoulder has hit the tackle bag on frame: {frame_count + 1}. Stopping analysis.")
                out.write(annotated_frame)  # Write the last annotated frame
                break

        out.write(annotated_frame)
        frame_count += 1

    # Plot the annotated frame for review
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
    plt.title('Annotated Frame')
    plt.axis('off')
    plt.show()

    cap.release()
    out.release()
    self.pose_estimator.pose.close()