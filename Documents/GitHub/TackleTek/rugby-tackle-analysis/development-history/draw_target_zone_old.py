import cv2
import numpy as np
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
    if not hasattr(self.rectangle_detector, 'bottom_of_bag_y'):
        print("self.rectangle_detector.bottom_of_bag_y is not defined.")
        return
    
     # Calculate the offset between the bag and the ankle
    offset = int(np.abs(avg_ankle_y - self.rectangle_detector.bottom_of_bag_y))
    
    y_min = int(min(avg_knee_y, avg_hip_y))
    y_max = int(max(avg_knee_y, avg_hip_y))

    y_ave = int(np.mean([avg_hip_y, avg_knee_y])) #+ offset
    y_std = 1.0 * np.abs(y_max - y_min) / 6

    # Approximate the mean value for the sternum ND
    avg_sternum_y = int(np.mean([avg_hip_y, avg_shoulder_y])) #+ offset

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
        cv2.line(frame, (x + x_norm, y), (x + x_norm, y), (0, 0, 0), 3)  # Black color for the curve

    # Calculate the score based on shoulder position
    shoulder_y = self.shoulder_positions[-1][1]  # Get the latest shoulder position
    distance_from_mean = abs(shoulder_y - y_ave)
    score = max(0, 100 - (distance_from_mean / (3 * y_std)) * 100)  # Score out of 100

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

    # Combine the scores from both NDs
    combined_score = (score + sternum_score) / 2

    # Display the combined score on the frame
    cv2.putText(frame, f'Combined Score: {combined_score:.2f}', (x + 2 * w, y_ave - 500), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)