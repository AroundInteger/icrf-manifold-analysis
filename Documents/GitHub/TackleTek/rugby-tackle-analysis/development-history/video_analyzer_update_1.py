import cv2
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp
from scipy.stats import norm
from pose_estimator import PoseEstimator
from blue_rectangle_detector import BlueRectangleDetector
from frame_annotator import FrameAnnotator
from draw_target_zone import draw_target_zone
from calculate_speeds import calculate_speeds
from plot_results import plot_results
from analyze_testing_RunVideo import analyze
#from analyze_testing_RunVideo import analyze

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
        analyze(self, start_frame)

    def estimate_sternum_position_improved(self, landmarks, vertical_offset=0.1):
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
        draw_target_zone(self, frame, x, w, hip_y, knee_y, landmarks)

    def calculate_speeds(self, fps):
        calculate_speeds(self, fps)

    def plot_results(self):
        plot_results(self)