#!/usr/bin/env python3
"""
Adaptive Tackle Bag Detector

Enhanced classical CV detector that learns parameters from annotation data.
Uses adaptive HSV ranges, geometric constraints, and multi-scale detection.

Based on generalized_tackle_bag_detector.py with learned parameters.
"""

import cv2
import numpy as np
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from collections import deque
import pickle

logger = logging.getLogger(__name__)

class AdaptiveTackleBagDetector:
    """Adaptive tackle bag detector with learned parameters."""
    
    def __init__(self, model_path: Optional[str] = None):
        """Initialize adaptive detector with optional pre-trained parameters."""
        self.model_path = model_path
        
        # Default parameters (will be updated during training)
        self.color_ranges = {
            'green': {
                'lower': np.array([5, 150, 140]),
                'upper': np.array([70, 255, 180]),
                'description': 'Green tackle bags (learned)'
            },
            'blue': {
                'lower': np.array([100, 50, 100]),
                'upper': np.array([140, 220, 220]),
                'description': 'Blue tackle bags (learned)'
            }
        }
        
        # Learned geometric constraints
        self.expected_width_range = (50, 300)
        self.expected_height_range = (20, 400)
        self.expected_ratio_range = (2.5, 3.5)  # 3.2:1 with tolerance
        
        # Adaptive morphological kernels
        self.kernel_small = np.ones((3, 3), np.uint8)
        self.kernel_medium = np.ones((7, 7), np.uint8)
        self.kernel_large = np.ones((10, 10), np.uint8)
        
        # Detection state
        self.detection_history = deque(maxlen=10)
        self.stable_detection = None
        self.frames_processed = 0
        self.stabilization_frames = 3
        
        # Tackle bag properties
        self.TB_lhs = 0
        self.TB_rhs = 0
        self.TB_top = 0
        self.TB_bottom = 0
        self.TB_width = 0
        self.TB_height = 0
        
        # Load pre-trained parameters if available
        if model_path and os.path.exists(model_path):
            self.load_parameters(model_path)
        
        logger.info("🎯 Adaptive Tackle Bag Detector initialized")
        if model_path:
            logger.info(f"   Loaded parameters from: {model_path}")
        else:
            logger.info("   Using default parameters (training mode)")
    
    def learn_parameters_from_annotations(self, annotation_data: List[Dict]) -> None:
        """Learn parameters from annotation data."""
        logger.info("🧠 Learning parameters from annotation data")
        
        if not annotation_data:
            logger.warning("⚠️  No annotation data provided")
            return
        
        # Extract color statistics from annotated regions
        color_stats = self.extract_color_statistics(annotation_data)
        
        # Update color ranges based on learned statistics
        self.update_color_ranges(color_stats)
        
        # Learn geometric constraints
        self.learn_geometric_constraints(annotation_data)
        
        # Learn morphological parameters
        self.learn_morphological_parameters(annotation_data)
        
        logger.info("✅ Parameters learned successfully")
    
    def extract_color_statistics(self, annotation_data: List[Dict]) -> Dict:
        """Extract color statistics from annotated regions."""
        logger.info("🎨 Extracting color statistics from annotations")
        
        color_samples = {'green': [], 'blue': []}
        
        for annotation in annotation_data:
            video_path = annotation.get('video_file', '')
            if not video_path or not os.path.exists(video_path):
                continue
            
            try:
                # Extract region from video
                region = self.extract_region_from_annotation(video_path, annotation)
                if region is None:
                    continue
                
                # Convert to HSV
                hsv_region = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
                
                # Determine color category based on detector used
                detector = annotation.get('detector', '')
                if 'green' in detector.lower():
                    color_samples['green'].append(hsv_region)
                elif 'blue' in detector.lower():
                    color_samples['blue'].append(hsv_region)
                else:
                    # Auto-detect dominant color
                    dominant_color = self.detect_dominant_color(hsv_region)
                    if dominant_color in color_samples:
                        color_samples[dominant_color].append(hsv_region)
                
            except Exception as e:
                logger.error(f"❌ Error processing annotation: {e}")
                continue
        
        # Compute statistics
        color_stats = {}
        for color, samples in color_samples.items():
            if samples:
                # Combine all samples
                combined_hsv = np.vstack([sample.reshape(-1, 3) for sample in samples])
                
                # Compute robust statistics
                h_mean, h_std = np.mean(combined_hsv[:, 0]), np.std(combined_hsv[:, 0])
                s_mean, s_std = np.mean(combined_hsv[:, 1]), np.std(combined_hsv[:, 1])
                v_mean, v_std = np.mean(combined_hsv[:, 2]), np.std(combined_hsv[:, 2])
                
                # Use percentiles for robust ranges
                h_lower = np.percentile(combined_hsv[:, 0], 5)
                h_upper = np.percentile(combined_hsv[:, 0], 95)
                s_lower = np.percentile(combined_hsv[:, 1], 5)
                s_upper = np.percentile(combined_hsv[:, 1], 95)
                v_lower = np.percentile(combined_hsv[:, 2], 5)
                v_upper = np.percentile(combined_hsv[:, 2], 95)
                
                color_stats[color] = {
                    'mean': [h_mean, s_mean, v_mean],
                    'std': [h_std, s_std, v_std],
                    'percentiles': {
                        'h': [h_lower, h_upper],
                        's': [s_lower, s_upper],
                        'v': [v_lower, v_upper]
                    },
                    'sample_count': len(samples)
                }
                
                logger.info(f"   {color}: {len(samples)} samples, H:{h_lower:.0f}-{h_upper:.0f}, S:{s_lower:.0f}-{s_upper:.0f}, V:{v_lower:.0f}-{v_upper:.0f}")
        
        return color_stats
    
    def extract_region_from_annotation(self, video_path: str, annotation: Dict) -> Optional[np.ndarray]:
        """Extract region from video based on annotation."""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None
            
            # Go to specific frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, annotation['frame_number'])
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                return None
            
            # Extract bounding box
            x, y, w, h = annotation['bbox']
            
            # Ensure bounds
            x = max(0, min(x, frame.shape[1] - 1))
            y = max(0, min(y, frame.shape[0] - 1))
            w = min(w, frame.shape[1] - x)
            h = min(h, frame.shape[0] - y)
            
            if w <= 0 or h <= 0:
                return None
            
            # Crop region
            region = frame[y:y+h, x:x+w]
            return region
            
        except Exception as e:
            logger.error(f"❌ Error extracting region: {e}")
            return None
    
    def detect_dominant_color(self, hsv_region: np.ndarray) -> str:
        """Detect dominant color in HSV region."""
        # Simple color detection based on hue
        h_values = hsv_region[:, :, 0].flatten()
        
        # Count pixels in different hue ranges
        green_count = np.sum((h_values >= 40) & (h_values <= 80))
        blue_count = np.sum((h_values >= 100) & (h_values <= 130))
        
        if green_count > blue_count:
            return 'green'
        else:
            return 'blue'
    
    def update_color_ranges(self, color_stats: Dict) -> None:
        """Update color ranges based on learned statistics."""
        logger.info("🎨 Updating color ranges from learned statistics")
        
        for color, stats in color_stats.items():
            if color in self.color_ranges:
                # Use percentiles for robust ranges
                h_range = stats['percentiles']['h']
                s_range = stats['percentiles']['s']
                v_range = stats['percentiles']['v']
                
                # Add some tolerance
                h_tolerance = (h_range[1] - h_range[0]) * 0.1
                s_tolerance = (s_range[1] - s_range[0]) * 0.1
                v_tolerance = (v_range[1] - v_range[0]) * 0.1
                
                lower = np.array([
                    max(0, h_range[0] - h_tolerance),
                    max(0, s_range[0] - s_tolerance),
                    max(0, v_range[0] - v_tolerance)
                ])
                
                upper = np.array([
                    min(179, h_range[1] + h_tolerance),
                    min(255, s_range[1] + s_tolerance),
                    min(255, v_range[1] + v_tolerance)
                ])
                
                self.color_ranges[color]['lower'] = lower
                self.color_ranges[color]['upper'] = upper
                
                logger.info(f"   {color}: H:{lower[0]:.0f}-{upper[0]:.0f}, S:{lower[1]:.0f}-{upper[1]:.0f}, V:{lower[2]:.0f}-{upper[2]:.0f}")
    
    def learn_geometric_constraints(self, annotation_data: List[Dict]) -> None:
        """Learn geometric constraints from annotation data."""
        logger.info("📐 Learning geometric constraints")
        
        widths = []
        heights = []
        ratios = []
        
        for annotation in annotation_data:
            x, y, w, h = annotation['bbox']
            if w > 0 and h > 0:
                widths.append(w)
                heights.append(h)
                ratios.append(h / w)
        
        if widths and heights and ratios:
            # Use percentiles for robust ranges
            self.expected_width_range = (
                int(np.percentile(widths, 5)),
                int(np.percentile(widths, 95))
            )
            self.expected_height_range = (
                int(np.percentile(heights, 5)),
                int(np.percentile(heights, 95))
            )
            self.expected_ratio_range = (
                np.percentile(ratios, 5),
                np.percentile(ratios, 95)
            )
            
            logger.info(f"   Width range: {self.expected_width_range}")
            logger.info(f"   Height range: {self.expected_height_range}")
            logger.info(f"   Aspect ratio range: {self.expected_ratio_range[0]:.2f}-{self.expected_ratio_range[1]:.2f}")
    
    def learn_morphological_parameters(self, annotation_data: List[Dict]) -> None:
        """Learn optimal morphological parameters."""
        logger.info("🔧 Learning morphological parameters")
        
        # For now, use adaptive kernel sizes based on typical dimensions
        if hasattr(self, 'expected_width_range'):
            avg_width = np.mean(self.expected_width_range)
            avg_height = np.mean(self.expected_height_range)
            
            # Scale kernels based on typical size
            scale_factor = min(avg_width, avg_height) / 100.0
            
            self.kernel_small = np.ones((max(3, int(3 * scale_factor)), max(3, int(3 * scale_factor))), np.uint8)
            self.kernel_medium = np.ones((max(5, int(7 * scale_factor)), max(5, int(7 * scale_factor))), np.uint8)
            self.kernel_large = np.ones((max(7, int(10 * scale_factor)), max(7, int(10 * scale_factor))), np.uint8)
            
            logger.info(f"   Kernel sizes: small={self.kernel_small.shape[0]}, medium={self.kernel_medium.shape[0]}, large={self.kernel_large.shape[0]}")
    
    def detect_tackle_bag(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect tackle bag using adaptive parameters."""
        # Try each color range
        for color_name, color_range in self.color_ranges.items():
            detection = self.detect_with_color_range(frame, color_range)
            if detection:
                return detection
        
        return None
    
    def detect_with_color_range(self, frame: np.ndarray, color_range: Dict) -> Optional[Tuple[int, int, int, int]]:
        """Detect tackle bag with specific color range."""
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask
        mask = cv2.inRange(hsv, color_range['lower'], color_range['upper'])
        
        # Apply multi-level morphological operations
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_small)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_small)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_medium)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_large)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_large)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Apply geometric constraints
            if self.validate_geometric_constraints(w, h):
                # Apply aspect ratio correction
                corrected_bbox = self.correct_aspect_ratio(x, y, w, h)
                
                # Stabilize detection
                return self.stabilize_detection(corrected_bbox)
        
        return None
    
    def validate_geometric_constraints(self, w: int, h: int) -> bool:
        """Validate if bounding box meets geometric constraints."""
        # Check size constraints
        if not (self.expected_width_range[0] <= w <= self.expected_width_range[1]):
            return False
        if not (self.expected_height_range[0] <= h <= self.expected_height_range[1]):
            return False
        
        # Check aspect ratio
        aspect_ratio = h / w if w > 0 else 0
        if not (self.expected_ratio_range[0] <= aspect_ratio <= self.expected_ratio_range[1]):
            return False
        
        return True
    
    def correct_aspect_ratio(self, x: int, y: int, w: int, h: int) -> Tuple[int, int, int, int]:
        """Correct aspect ratio to expected range."""
        aspect_ratio = h / w if w > 0 else 0
        target_ratio = np.mean(self.expected_ratio_range)
        
        if aspect_ratio < target_ratio:
            # Too wide, increase height
            new_h = int(w * target_ratio)
            y = max(0, y - (new_h - h) // 2)
            h = new_h
        elif aspect_ratio > target_ratio:
            # Too tall, increase width
            new_w = int(h / target_ratio)
            x = max(0, x - (new_w - w) // 2)
            w = new_w
        
        return (x, y, w, h)
    
    def stabilize_detection(self, detection: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """Stabilize detection using temporal smoothing."""
        self.detection_history.append(detection)
        self.frames_processed += 1
        
        if self.frames_processed < self.stabilization_frames:
            return detection
        
        # Calculate average detection
        avg_x = np.mean([d[0] for d in self.detection_history])
        avg_y = np.mean([d[1] for d in self.detection_history])
        avg_w = np.mean([d[2] for d in self.detection_history])
        avg_h = np.mean([d[3] for d in self.detection_history])
        
        self.stable_detection = (int(avg_x), int(avg_y), int(avg_w), int(avg_h))
        
        # Update stored dimensions
        x, y, w, h = self.stable_detection
        self.TB_lhs = x
        self.TB_rhs = x + w
        self.TB_top = y
        self.TB_bottom = y + h
        self.TB_width = w
        self.TB_height = h
        
        return self.stable_detection
    
    def save_parameters(self, output_path: str) -> None:
        """Save learned parameters to file."""
        parameters = {
            'color_ranges': {
                color: {
                    'lower': range_dict['lower'].tolist(),
                    'upper': range_dict['upper'].tolist(),
                    'description': range_dict['description']
                }
                for color, range_dict in self.color_ranges.items()
            },
            'geometric_constraints': {
                'expected_width_range': self.expected_width_range,
                'expected_height_range': self.expected_height_range,
                'expected_ratio_range': self.expected_ratio_range
            },
            'morphological_parameters': {
                'kernel_small_shape': self.kernel_small.shape,
                'kernel_medium_shape': self.kernel_medium.shape,
                'kernel_large_shape': self.kernel_large.shape
            }
        }
        
        with open(output_path, 'w') as f:
            json.dump(parameters, f, indent=2)
        
        logger.info(f"💾 Parameters saved to: {output_path}")
    
    def load_parameters(self, model_path: str) -> None:
        """Load parameters from file."""
        try:
            with open(model_path, 'r') as f:
                parameters = json.load(f)
            
            # Load color ranges
            for color, range_dict in parameters['color_ranges'].items():
                if color in self.color_ranges:
                    self.color_ranges[color]['lower'] = np.array(range_dict['lower'])
                    self.color_ranges[color]['upper'] = np.array(range_dict['upper'])
            
            # Load geometric constraints
            if 'geometric_constraints' in parameters:
                self.expected_width_range = tuple(parameters['geometric_constraints']['expected_width_range'])
                self.expected_height_range = tuple(parameters['geometric_constraints']['expected_height_range'])
                self.expected_ratio_range = tuple(parameters['geometric_constraints']['expected_ratio_range'])
            
            # Load morphological parameters
            if 'morphological_parameters' in parameters:
                small_shape = parameters['morphological_parameters']['kernel_small_shape']
                medium_shape = parameters['morphological_parameters']['kernel_medium_shape']
                large_shape = parameters['morphological_parameters']['kernel_large_shape']
                
                self.kernel_small = np.ones(small_shape, np.uint8)
                self.kernel_medium = np.ones(medium_shape, np.uint8)
                self.kernel_large = np.ones(large_shape, np.uint8)
            
            logger.info("✅ Parameters loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Error loading parameters: {e}")


def main():
    """Main function for testing adaptive detector."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Adaptive Tackle Bag Detector')
    parser.add_argument('--train', action='store_true', help='Train detector from annotations')
    parser.add_argument('--annotation_dir', default='annotation_data', help='Annotation directory')
    parser.add_argument('--model_path', help='Path to save/load model')
    parser.add_argument('--test_video', help='Test video path')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = AdaptiveTackleBagDetector()
    
    if args.train:
        # Training mode
        from utils.data_loader import TackleBagDataLoader
        
        loader = TackleBagDataLoader(args.annotation_dir)
        annotations = loader.load_annotations()
        
        if annotations:
            detector.learn_parameters_from_annotations(annotations)
            
            if args.model_path:
                detector.save_parameters(args.model_path)
        else:
            logger.error("❌ No annotations found for training")
    
    if args.test_video:
        # Test mode
        cap = cv2.VideoCapture(args.test_video)
        if not cap.isOpened():
            logger.error(f"❌ Could not open video: {args.test_video}")
            return
        
        logger.info("🎬 Testing detector on video")
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            detection = detector.detect_tackle_bag(frame)
            
            if detection:
                x, y, w, h = detection
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, "Tackle Bag", (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow("Adaptive Detector Test", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_count += 1
            if frame_count % 30 == 0:
                logger.info(f"   Processed {frame_count} frames")
        
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
