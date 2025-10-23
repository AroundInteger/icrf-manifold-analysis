#!/usr/bin/env python3
"""
Enhanced Rugby Tackle Analysis System with Hybrid Tackle Bag Detection

Integrates the hybrid tackle bag detector with the existing rugby analysis system.
Supports multiple detector modes: blue, green, adaptive, and hybrid.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp
from scipy.stats import norm
from collections import deque
import argparse
import os
from pathlib import Path
from typing import Optional, Dict, List, Tuple

# Import our modules
from pose_estimator import PoseEstimator
from blue_rectangle_detector import BlueRectangleDetector
from green_tackle_bag_detector import TackleBagDetector as GreenTackleBagDetector
from adaptive_tackle_bag_detector import AdaptiveTackleBagDetector
from hybrid_tackle_bag_detector import HybridTackleBagDetector
from frame_annotator import FrameAnnotator

class LandmarkSmoother:
    """Smooths pose landmarks using moving averages and outlier detection."""
    
    def __init__(self, window_size=5, outlier_threshold=2.0):
        self.window_size = window_size
        self.outlier_threshold = outlier_threshold
        self.landmark_history = {}
        self.smoothed_landmarks = {}
    
    def smooth_landmarks(self, landmarks):
        """Apply smoothing to pose landmarks including feet."""
        if not landmarks:
            return None
        
        smoothed = {}
        
        for landmark_name, landmark in landmarks.items():
            # Initialize history for new landmarks
            if landmark_name not in self.landmark_history:
                self.landmark_history[landmark_name] = deque(maxlen=self.window_size)
            
            # Add current position to history
            current_pos = np.array([landmark.x, landmark.y, landmark.z])
            self.landmark_history[landmark_name].append(current_pos)
            
            # Calculate smoothed position
            if len(self.landmark_history[landmark_name]) >= 3:
                # Get recent positions
                positions = np.array(list(self.landmark_history[landmark_name]))
                
                # Remove outliers
                positions = self._remove_outliers(positions)
                
                # Calculate moving average
                smoothed_pos = np.mean(positions, axis=0)
            else:
                # Use current position if not enough history
                smoothed_pos = current_pos
            
            # Create smoothed landmark
            smoothed_landmark = type(landmark)()
            smoothed_landmark.x = smoothed_pos[0]
            smoothed_landmark.y = smoothed_pos[1]
            smoothed_landmark.z = smoothed_pos[2]
            smoothed_landmark.visibility = landmark.visibility
            
            smoothed[landmark_name] = smoothed_landmark
        
        return smoothed
    
    def _remove_outliers(self, positions):
        """Remove outliers from position history."""
        if len(positions) < 3:
            return positions
        
        # Calculate median and median absolute deviation
        median = np.median(positions, axis=0)
        mad = np.median(np.abs(positions - median), axis=0)
        
        # Avoid division by zero
        mad = np.where(mad == 0, 1, mad)
        
        # Calculate z-scores
        z_scores = np.abs((positions - median) / mad)
        
        # Keep positions where all coordinates are within threshold
        mask = np.all(z_scores < self.outlier_threshold, axis=1)
        
        return positions[mask] if np.any(mask) else positions

class NinePointStencil:
    """9-point stencil for numerical differentiation with adaptive endpoint handling."""
    
    def __init__(self):
        self.velocity_history = deque(maxlen=9)
        self.acceleration_history = deque(maxlen=9)
    
    def calculate_velocity(self, positions, frame_rate=30.0):
        """Calculate velocity using 9-point stencil with adaptive endpoints."""
        if len(positions) < 2:
            return np.zeros_like(positions)
        
        velocities = np.zeros_like(positions)
        dt = 1.0 / frame_rate
        
        for i in range(len(positions)):
            if i < 4:
                # Use forward difference for start points
                if i == 0:
                    velocities[i] = (positions[i+1] - positions[i]) / dt
                elif i == 1:
                    velocities[i] = (positions[i+1] - positions[i-1]) / (2*dt)
                elif i == 2:
                    velocities[i] = (-positions[i+2] + 4*positions[i+1] - 3*positions[i]) / (2*dt)
                else:  # i == 3
                    velocities[i] = (-2*positions[i+2] + 9*positions[i+1] - 18*positions[i] + 11*positions[i-1]) / (6*dt)
            elif i >= len(positions) - 4:
                # Use backward difference for end points
                if i == len(positions) - 1:
                    velocities[i] = (positions[i] - positions[i-1]) / dt
                elif i == len(positions) - 2:
                    velocities[i] = (positions[i+1] - positions[i-1]) / (2*dt)
                elif i == len(positions) - 3:
                    velocities[i] = (3*positions[i] - 4*positions[i-1] + positions[i-2]) / (2*dt)
                else:  # i == len(positions) - 4
                    velocities[i] = (11*positions[i+1] - 18*positions[i] + 9*positions[i-1] - 2*positions[i-2]) / (6*dt)
            else:
                # Use 9-point stencil for middle points
                velocities[i] = (
                    -1*positions[i-4] + 8*positions[i-3] - 64*positions[i-2] + 512*positions[i-1] -
                    512*positions[i+1] + 64*positions[i+2] - 8*positions[i+3] + 1*positions[i+4]
                ) / (840*dt)
        
        return velocities
    
    def calculate_acceleration(self, velocities, frame_rate=30.0):
        """Calculate acceleration using 9-point stencil."""
        return self.calculate_velocity(velocities, frame_rate)

class RugbyAnalyzerHybrid:
    """Enhanced rugby tackle analyzer with hybrid tackle bag detection."""
    
    def __init__(self, detector_mode='blue', model_dir='models'):
        """Initialize analyzer with specified detector mode."""
        self.detector_mode = detector_mode
        self.model_dir = model_dir
        
        # Initialize pose estimator
        self.pose_estimator = PoseEstimator()
        
        # Initialize tackle bag detector based on mode
        self.tackle_bag_detector = self._initialize_detector()
        
        # Initialize other components
        self.frame_annotator = FrameAnnotator()
        self.landmark_smoother = LandmarkSmoother()
        self.nine_point_stencil = NinePointStencil()
        
        # Analysis data
        self.analysis_data = {
            'frame_count': 0,
            'landmarks': [],
            'smoothed_landmarks': [],
            'tackle_bag_positions': [],
            'distances': [],
            'speeds': [],
            'accelerations': [],
            'collision_frame': None,
            'performance_scores': []
        }
        
        # Tackle bag properties
        self.TB_lhs = 0
        self.TB_rhs = 0
        self.TB_top = 0
        self.TB_bottom = 0
        self.TB_width = 0
        self.TB_height = 0
        
        print(f"🎯 Rugby Analyzer initialized with {detector_mode} detector")
    
    def _extract_landmarks(self, pose_results):
        """Extract landmarks from MediaPipe pose results."""
        if not pose_results.pose_landmarks:
            return None
        
        landmarks = {}
        pose_landmarks = pose_results.pose_landmarks.landmark
        
        # Extract key landmarks
        landmark_mapping = {
            'left_shoulder': pose_landmarks[11],
            'right_shoulder': pose_landmarks[12],
            'left_hip': pose_landmarks[23],
            'right_hip': pose_landmarks[24],
            'left_knee': pose_landmarks[25],
            'right_knee': pose_landmarks[26],
            'left_ankle': pose_landmarks[27],
            'right_ankle': pose_landmarks[28]
        }
        
        return landmark_mapping
    
    def _initialize_detector(self):
        """Initialize the appropriate tackle bag detector."""
        if self.detector_mode == 'blue':
            return BlueRectangleDetector()
        elif self.detector_mode == 'green':
            return GreenTackleBagDetector()
        elif self.detector_mode == 'adaptive':
            cv_model_path = os.path.join(self.model_dir, 'adaptive_cv_detector.json')
            return AdaptiveTackleBagDetector(cv_model_path)
        elif self.detector_mode == 'hybrid':
            cv_model_path = os.path.join(self.model_dir, 'adaptive_cv_detector.json')
            ml_model_path = os.path.join(self.model_dir, 'ml_validator.pkl')
            return HybridTackleBagDetector(cv_model_path, ml_model_path)
        else:
            raise ValueError(f"Unknown detector mode: {self.detector_mode}")
    
    def detect_tackle_bag(self, frame):
        """Detect tackle bag using the configured detector."""
        if self.detector_mode in ['blue', 'green']:
            # Use original detection methods
            if self.detector_mode == 'blue':
                return self.tackle_bag_detector.detect(frame)
            else:  # green
                return self.tackle_bag_detector.detect_tackle_bag(frame)
        else:
            # Use new detection methods
            if hasattr(self.tackle_bag_detector, 'detect_tackle_bag'):
                return self.tackle_bag_detector.detect_tackle_bag(frame)
            else:
                return self.tackle_bag_detector.detect(frame)
    
    def analyze_video(self, video_path, output_path=None, max_frames=None):
        """Analyze rugby tackle video with hybrid detection."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Could not open video: {video_path}")
            return
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📊 Video: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Setup output video
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret or (max_frames and frame_count >= max_frames):
                break
            
            # Detect tackle bag
            tackle_bag_bbox = self.detect_tackle_bag(frame)
            
            if tackle_bag_bbox:
                x, y, w, h = tackle_bag_bbox
                self.TB_lhs = x
                self.TB_rhs = x + w
                self.TB_top = y
                self.TB_bottom = y + h
                self.TB_width = w
                self.TB_height = h
                
                # Draw tackle bag detection
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{self.detector_mode.upper()} Detection", 
                           (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Detect pose
            pose_results = self.pose_estimator.process_frame(frame)
            landmarks = self._extract_landmarks(pose_results)
            
            if landmarks:
                # Smooth landmarks
                smoothed_landmarks = self.landmark_smoother.smooth_landmarks(landmarks)
                
                if smoothed_landmarks:
                    # Store analysis data
                    self.analysis_data['landmarks'].append(landmarks)
                    self.analysis_data['smoothed_landmarks'].append(smoothed_landmarks)
                    self.analysis_data['tackle_bag_positions'].append(tackle_bag_bbox)
                    
                    # Calculate distances and speeds
                    self._calculate_metrics(smoothed_landmarks, tackle_bag_bbox, fps)
                    
                    # Draw pose landmarks
                    self._draw_pose_landmarks(frame, smoothed_landmarks)
                    
                    # Draw performance indicators
                    self._draw_performance_indicators(frame, smoothed_landmarks)
            
            # Draw frame info
            cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Detector: {self.detector_mode.upper()}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Write frame to output video
            if output_path:
                out.write(frame)
            
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"   Processed {frame_count} frames")
        
        cap.release()
        if output_path:
            out.release()
        
        print(f"✅ Analysis completed: {frame_count} frames processed")
        
        # Generate analysis report
        self._generate_analysis_report()
    
    def _calculate_metrics(self, landmarks, tackle_bag_bbox, fps):
        """Calculate performance metrics."""
        if not landmarks or not tackle_bag_bbox:
            return
        
        # Extract key landmarks
        left_hip = landmarks.get('left_hip')
        right_hip = landmarks.get('right_hip')
        left_shoulder = landmarks.get('left_shoulder')
        right_shoulder = landmarks.get('right_shoulder')
        left_ankle = landmarks.get('left_ankle')
        right_ankle = landmarks.get('right_ankle')
        
        if not all([left_hip, right_hip, left_shoulder, right_shoulder]):
            return
        
        # Calculate center points
        hip_center = np.array([
            (left_hip.x + right_hip.x) / 2,
            (left_hip.y + right_hip.y) / 2
        ])
        
        shoulder_center = np.array([
            (left_shoulder.x + right_shoulder.x) / 2,
            (left_shoulder.y + right_shoulder.y) / 2
        ])
        
        # Calculate tackle bag center
        x, y, w, h = tackle_bag_bbox
        tackle_bag_center = np.array([x + w/2, y + h/2])
        
        # Calculate distances
        hip_distance = np.linalg.norm(hip_center - tackle_bag_center)
        shoulder_distance = np.linalg.norm(shoulder_center - tackle_bag_center)
        
        self.analysis_data['distances'].append({
            'hip_distance': hip_distance,
            'shoulder_distance': shoulder_distance,
            'frame': self.analysis_data['frame_count']
        })
        
        # Calculate speeds (using 9-point stencil)
        if len(self.analysis_data['distances']) >= 9:
            hip_distances = [d['hip_distance'] for d in self.analysis_data['distances'][-9:]]
            shoulder_distances = [d['shoulder_distance'] for d in self.analysis_data['distances'][-9:]]
            
            hip_speeds = self.nine_point_stencil.calculate_velocity(np.array(hip_distances), fps)
            shoulder_speeds = self.nine_point_stencil.calculate_velocity(np.array(shoulder_distances), fps)
            
            self.analysis_data['speeds'].append({
                'hip_speed': hip_speeds[-1] if len(hip_speeds) > 0 else 0,
                'shoulder_speed': shoulder_speeds[-1] if len(shoulder_speeds) > 0 else 0,
                'frame': self.analysis_data['frame_count']
            })
        
        # Detect collision
        if self.analysis_data['collision_frame'] is None and hip_distance < 50:
            self.analysis_data['collision_frame'] = self.analysis_data['frame_count']
            print(f"💥 Collision detected at frame {self.analysis_data['frame_count']}")
        
        self.analysis_data['frame_count'] += 1
    
    def _draw_pose_landmarks(self, frame, landmarks):
        """Draw pose landmarks on frame."""
        # Draw key landmarks
        key_landmarks = ['left_hip', 'right_hip', 'left_shoulder', 'right_shoulder', 
                        'left_ankle', 'right_ankle', 'left_knee', 'right_knee']
        
        for landmark_name in key_landmarks:
            if landmark_name in landmarks:
                landmark = landmarks[landmark_name]
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                
                # Color code landmarks
                if 'hip' in landmark_name:
                    color = (255, 0, 0)  # Red
                elif 'shoulder' in landmark_name:
                    color = (0, 0, 255)  # Blue
                elif 'ankle' in landmark_name:
                    color = (0, 255, 255)  # Yellow
                else:
                    color = (255, 255, 255)  # White
                
                cv2.circle(frame, (x, y), 5, color, -1)
                cv2.putText(frame, landmark_name.replace('_', ' '), 
                           (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    def _draw_performance_indicators(self, frame, landmarks):
        """Draw performance indicators."""
        if not self.analysis_data['distances']:
            return
        
        # Get latest distance
        latest_distance = self.analysis_data['distances'][-1]
        hip_distance = latest_distance['hip_distance']
        
        # Draw distance indicator
        cv2.putText(frame, f"Hip Distance: {hip_distance:.1f}px", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw collision indicator
        if self.analysis_data['collision_frame'] is not None:
            cv2.putText(frame, f"COLLISION at frame {self.analysis_data['collision_frame']}", 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    def _generate_analysis_report(self):
        """Generate analysis report."""
        print("\n" + "="*60)
        print("📊 RUGBY TACKLE ANALYSIS REPORT")
        print("="*60)
        print(f"Detector Mode: {self.detector_mode.upper()}")
        print(f"Total Frames: {self.analysis_data['frame_count']}")
        print(f"Frames with Pose: {len(self.analysis_data['landmarks'])}")
        print(f"Frames with Tackle Bag: {len([p for p in self.analysis_data['tackle_bag_positions'] if p is not None])}")
        
        if self.analysis_data['collision_frame']:
            print(f"Collision Frame: {self.analysis_data['collision_frame']}")
        
        if self.analysis_data['distances']:
            distances = [d['hip_distance'] for d in self.analysis_data['distances']]
            print(f"Average Hip Distance: {np.mean(distances):.1f}px")
            print(f"Min Hip Distance: {np.min(distances):.1f}px")
        
        if self.analysis_data['speeds']:
            speeds = [s['hip_speed'] for s in self.analysis_data['speeds']]
            print(f"Average Hip Speed: {np.mean(speeds):.1f}px/s")
            print(f"Max Hip Speed: {np.max(speeds):.1f}px/s")
        
        print("="*60)
    
    def get_detector_info(self):
        """Get information about the current detector."""
        if hasattr(self.tackle_bag_detector, 'get_detection_info'):
            return self.tackle_bag_detector.get_detection_info()
        else:
            return {
                'detector_mode': self.detector_mode,
                'model_loaded': False
            }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Rugby Tackle Analysis with Hybrid Detection')
    parser.add_argument('--input', required=True, help='Input video path')
    parser.add_argument('--output', help='Output video path')
    parser.add_argument('--detector', choices=['blue', 'green', 'adaptive', 'hybrid'], 
                       default='blue', help='Tackle bag detector mode')
    parser.add_argument('--model_dir', default='models', help='Model directory')
    parser.add_argument('--frames', type=int, help='Maximum frames to process')
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = RugbyAnalyzerHybrid(args.detector, args.model_dir)
    
    # Print detector info
    detector_info = analyzer.get_detector_info()
    print(f"🎯 Detector Info: {detector_info}")
    
    # Run analysis
    analyzer.analyze_video(args.input, args.output, args.frames)


if __name__ == "__main__":
    main()
