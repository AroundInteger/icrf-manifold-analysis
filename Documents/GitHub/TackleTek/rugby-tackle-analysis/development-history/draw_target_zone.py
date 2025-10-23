import cv2
import numpy as np
import mediapipe as mp
from scipy.stats import norm

def draw_target_zone(self, frame, x, w, hip_y, knee_y, landmarks):
    if not self.hip_heights or not self.knee_heights or not self.shoulder_positions:
        print("No hip, knee, or shoulder heights available.")
        return

    avg_hip_y = np.mean(self.hip_heights)
    avg_knee_y = np.mean(self.knee_heights)
    avg_shoulder_y = np.mean([pos[1] for pos in self.shoulder_positions])
    avg_ankle_y = np.mean([pos[1] for pos in self.ankle_positions])

    # Ensure self.bag_y is defined
    if not hasattr(self.rectangle_detector, 'TB_bottom'):
        print("self.rectangle_detector.TB_bottom is not defined.")
        return

    offset = int(avg_ankle_y - self.rectangle_detector.TB_bottom) # Calculate the offset between the bag and the ankle

    y_min = int(min(avg_knee_y, avg_hip_y))
    y_max = int(max(avg_knee_y, avg_hip_y))

    y_ave = int(np.mean([avg_hip_y, avg_knee_y]))  + offset
    y_std = 1.0 * np.abs(y_max - y_min) / 6

    # Approximate the mean value for the sternum ND
    avg_sternum_y = int(np.mean([avg_hip_y, avg_shoulder_y]))  + offset

    # Calculate the bi-ND values
    bi_nd_values = np.zeros(frame.shape[0])
    for y in range(frame.shape[0]):
        shoulder_nd = norm.pdf(y, loc=y_ave, scale=y_std)
        sternum_nd = norm.pdf(y, loc=avg_sternum_y, scale=y_std)
        bi_nd_values[y] = shoulder_nd + sternum_nd

    # Normalize the bi-ND values
    bi_nd_values /= np.max(bi_nd_values)

    y_min_biND = int(avg_shoulder_y - 3 * y_std)
    y_max_biND = y_max

    # Draw the bi-ND curve on the frame within the tackle bag
    for y in range(y_min_biND, y_max_biND):
        x_norm = int(bi_nd_values[y] * w)
        cv2.line(frame, (x + x_norm, y), (x + x_norm, y), (0, 0, 0), 5)  # Black color for the curve

    # Annotate the mean positions of the shoulder and sternum NDs
    cv2.circle(frame, (x + w // 2, y_ave), 5, (0, 255, 0), -1)  # Green circle for shoulder ND mean
    cv2.circle(frame, (x + w // 2, avg_sternum_y), 5, (255, 0, 0), -1)  # Blue circle for sternum ND mean

    # Calculate the score based on shoulder position
    shoulder_y = self.shoulder_positions[-1][1]  # Get the latest shoulder position
    distance_from_mean = abs(shoulder_y - y_ave)
    shoulder_score = max(0, 100 - (distance_from_mean / (3 * y_std)) * 100)  # Score out of 100

    # Initialize sternum_score
    sternum_score = 0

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

        # Calculate the score based on sternum position
        distance_from_sternum_mean = abs(shoulder_y - sternum_y)
        sternum_score = max(0, 100 - (distance_from_sternum_mean / (3 * y_std)) * 100)  # Score out of 100

    # Calculate the distance of the player's foot from the 'front' of the tackle bag
    right_shoulder = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER]
    right_hip = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_HIP]
    right_ankle = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_ANKLE]
    left_foot_index = landmarks[mp.solutions.pose.PoseLandmark.LEFT_FOOT_INDEX]
    right_foot_index = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_FOOT_INDEX]

    shoulder_x, shoulder_y = int(right_shoulder.x * frame.shape[1]), int(right_shoulder.y * frame.shape[0])
    hip_x, hip_y = int(right_hip.x * frame.shape[1]), int(right_hip.y * frame.shape[0])
    ankle_x, ankle_y = int(right_ankle.x * frame.shape[1]), int(right_ankle.y * frame.shape[0])
    left_foot_index_x, left_foot_index_y = int(left_foot_index.x * frame.shape[1]), int(left_foot_index.y * frame.shape[0])
    right_foot_index_x, right_foot_index_y = int(right_foot_index.x * frame.shape[1]), int(right_foot_index.y * frame.shape[0])

    shoulder_hip_distance = np.sqrt((shoulder_x - hip_x) ** 2 + (shoulder_y - hip_y) ** 2)
    mean_foot_position = self.rectangle_detector.TB_lhs - shoulder_hip_distance / 2
    std_foot_distance = shoulder_hip_distance / 6

    # Calculate the foot score
    foot_distance = np.abs(left_foot_index_x - mean_foot_position)
    foot_score = norm.pdf(foot_distance, loc=0, scale=std_foot_distance)
    foot_score = max(0, 100 * foot_score / norm.pdf(0, loc=0, scale=std_foot_distance))  # Normalize to 100

    print(f"foot score {foot_score} offset {offset}")

    # Draw the foot position ND curve on the frame
    foot_nd_values = np.zeros(frame.shape[1])
    for x_pos in range(frame.shape[1]):
        foot_nd_values[x_pos] = norm.pdf(x_pos, loc=mean_foot_position, scale=std_foot_distance)

    # Normalize the foot ND values
    foot_nd_values /= np.max(foot_nd_values)

    for x_pos in range(frame.shape[1]):
        y_norm = int(foot_nd_values[x_pos] * w)
        cv2.line(frame, (x_pos, self.rectangle_detector.TB_bottom - y_norm), (x_pos, self.rectangle_detector.TB_bottom - y_norm), (0, 0, 0), 5)  # Black color for the curve

    # Annotate the mean position of the foot ND
    cv2.circle(frame, (int(mean_foot_position), self.rectangle_detector.TB_bottom), 5, (0, 0, 255), -1)  # Red circle for foot ND mean
    
    # Combine the scores from both NDs
    combined_score = (shoulder_score + sternum_score + foot_score) / 3
    # Display the scores on the frame
    cv2.putText(frame, f'Shoulder Score: {shoulder_score:.2f}', (x + 2 * w, y_ave - 600), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f'Sternum Score: {sternum_score:.2f}', (x + 2 * w, y_ave - 550), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f'Foot Score: {foot_score:.2f}', (x + 2 * w, y_ave - 500), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f'Combined Score: {combined_score:.2f}', (x + 2 * w, y_ave - 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)