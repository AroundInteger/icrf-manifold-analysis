#!/usr/bin/env python3
"""
Generalized Tackle Bag Detector

This detector adapts the TackleTekAI approach to work across different colors
and backgrounds, creating a robust solution for both red/orange and green tackle bags.

Based on TackleTekAI tackle_bag_detector.py with enhancements for:
- Multi-color detection (red/orange and green)
- Adaptive color range detection
- Background-agnostic detection
- Generalized morphological operations

Usage:
    python generalized_tackle_bag_detector.py [video_path] [--color-mode auto|red|green]
"""

import cv2
import numpy as np
import json
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GeneralizedTackleBagDetector:
    """Generalized tackle bag detector for multiple colors and backgrounds."""
    
    def __init__(self, color_mode: str = "auto"):
        self.color_mode = color_mode
        
        # Color ranges for different tackle bag types
        self.color_ranges = {
            'green': {
                'lower': np.array([5, 150, 140]),
                'upper': np.array([70, 255, 180]),
                'description': 'Green tackle bags (session2)'
            },
            'red_orange': {
                'lower': np.array([0, 50, 50]),
                'upper': np.array([20, 255, 255]),
                'description': 'Red/Orange tackle bags (session1)'
            },
            'red_orange_alt': {
                'lower': np.array([160, 50, 50]),
                'upper': np.array([180, 255, 255]),
                'description': 'Red/Orange tackle bags (alternative range)'
            }
        }
        
        # Adaptive morphological kernels based on resolution
        self.kernel_small = np.ones((3, 3), np.uint8)
        self.kernel_medium = np.ones((7, 7), np.uint8)
        self.kernel_large = np.ones((10, 10), np.uint8)
        
        # Tackle bag properties
        self.TB_lhs = 0
        self.TB_rhs = 0
        self.TB_top = 0
        self.TB_bottom = 0
        self.TB_width = 0
        self.TB_height = 0
        
        # Detection stabilization
        self.detection_history = []
        self.stable_detection = None
        self.frames_processed = 0
        self.stabilization_frames = 3  # Increased for better stability
        
        # Color monitoring
        self.last_color_ratio = 0
        self.color_change_threshold = 0.3  # 30% change threshold
        self.detected_color_mode = None
        
        # Expected tackle bag dimensions (adaptive)
        self.expected_width_range = (50, 300)   # Width range in pixels (more flexible)
        self.expected_height_range = (20, 400)  # Height range in pixels (much more flexible)
        self.expected_ratio_range = (0.2, 3.0)  # Aspect ratio range (much more flexible)
        
        logger.info(f"🎯 Generalized Tackle Bag Detector initialized")
        logger.info(f"   Color mode: {color_mode}")
        logger.info(f"   Available color ranges: {list(self.color_ranges.keys())}")

    def detect_dominant_color(self, frame: np.ndarray) -> str:
        """Detect the dominant tackle bag color in the frame."""
        logger.info("🔍 Detecting dominant tackle bag color...")
        
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Test each color range
        color_scores = {}
        
        for color_name, color_range in self.color_ranges.items():
            # Create mask
            mask = cv2.inRange(hsv, color_range['lower'], color_range['upper'])
            
            # Apply basic morphological operations
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_small)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_medium)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Get largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(largest_contour)
                aspect_ratio = h / w if w > 0 else 0
                
                # Score based on area, aspect ratio, and position
                score = 0
                
                # Area score (prefer larger areas)
                if area > 5000:  # Minimum area threshold
                    score += area / 10000
                
                # Aspect ratio score (prefer tackle bag-like ratios)
                if self.expected_ratio_range[0] <= aspect_ratio <= self.expected_ratio_range[1]:
                    score += 2.0
                
                # Position score (prefer right side of frame)
                frame_width = frame.shape[1]
                if x > frame_width * 0.6:  # Right side preference
                    score += 1.0
                
                color_scores[color_name] = score
                logger.info(f"   {color_name}: score={score:.2f}, area={area:.0f}, ratio={aspect_ratio:.2f}")
            else:
                color_scores[color_name] = 0
                logger.info(f"   {color_name}: no contours found")
        
        # Select best color
        if color_scores:
            best_color = max(color_scores, key=color_scores.get)
            best_score = color_scores[best_color]
            
            if best_score > 1.0:  # Minimum score threshold
                logger.info(f"   ✅ Detected dominant color: {best_color} (score: {best_score:.2f})")
                return best_color
            else:
                logger.warning(f"   ⚠️  No color scored above threshold. Best: {best_color} (score: {best_score:.2f})")
                return best_color  # Return best even if low score
        else:
            logger.error("   ❌ No colors detected")
            return "green"  # Default fallback

    def check_color_change(self, frame: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
        """Check if the color properties within the boundary have changed significantly."""
        # Extract the region of interest
        roi = frame[y:y+h, x:x+w]
        if roi.size == 0:
            return True
            
        # Convert to HSV
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Create mask for detected color
        if self.detected_color_mode and self.detected_color_mode in self.color_ranges:
            color_range = self.color_ranges[self.detected_color_mode]
            mask = cv2.inRange(hsv_roi, color_range['lower'], color_range['upper'])
        else:
            # Fallback to green
            mask = cv2.inRange(hsv_roi, self.color_ranges['green']['lower'], self.color_ranges['green']['upper'])
        
        # Calculate color ratio
        color_ratio = np.sum(mask > 0) / mask.size
        
        # Check for significant change
        if self.last_color_ratio > 0:
            change = abs(color_ratio - self.last_color_ratio)
            if change > self.color_change_threshold:
                return True
                
        self.last_color_ratio = color_ratio
        return False

    def stabilize_dimensions(self, detection: Tuple[int, int, int, int]) -> Optional[Tuple[int, int, int, int]]:
        """Stabilize dimensions after collecting enough frames."""
        if detection is None:
            return None
            
        self.detection_history.append(detection)
        self.frames_processed += 1
        
        if self.frames_processed < self.stabilization_frames:
            return detection
            
        # Calculate average dimensions
        avg_x = np.mean([d[0] for d in self.detection_history])
        avg_y = np.mean([d[1] for d in self.detection_history])
        avg_w = np.mean([d[2] for d in self.detection_history])
        avg_h = np.mean([d[3] for d in self.detection_history])
        
        # Store stable detection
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

    def detect_tackle_bag(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect tackle bag in the frame using generalized approach."""
        # Auto-detect color mode if needed
        if self.color_mode == "auto" and self.detected_color_mode is None:
            self.detected_color_mode = self.detect_dominant_color(frame)
            logger.info(f"🎨 Auto-detected color mode: {self.detected_color_mode}")
        
        # If we have a stable detection, check for color changes
        if self.stable_detection:
            x, y, w, h = self.stable_detection
            if self.check_color_change(frame, x, y, w, h):
                # Reset detection if color has changed significantly
                self.detection_history = []
                self.frames_processed = 0
                self.stable_detection = None
                self.last_color_ratio = 0
                logger.info("🔄 Color change detected - resetting detection")
        
        # Determine color range to use
        if self.color_mode == "auto":
            color_range = self.color_ranges.get(self.detected_color_mode, self.color_ranges['green'])
        else:
            color_range = self.color_ranges.get(self.color_mode, self.color_ranges['green'])
        
        # Convert to HSV and create mask
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, color_range['lower'], color_range['upper'])
        
        # Apply morphological operations to clean up the mask
        # First, remove noise with small kernel
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_small)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_small)
        
        # Then, connect nearby regions with medium kernel
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_medium)
        
        # Finally, fill holes and remove small objects with large kernel
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_large)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_large)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get the largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            area = cv2.contourArea(largest_contour)
            
            logger.debug(f"   🔍 Found contour: bbox=({x}, {y}, {w}, {h}), area={area:.0f}")
            
            # Validate dimensions
            if (self.expected_width_range[0] <= w <= self.expected_width_range[1] and
                self.expected_height_range[0] <= h <= self.expected_height_range[1]):
                
                # Adjust aspect ratio if needed
                aspect_ratio = h / w
                if aspect_ratio < self.expected_ratio_range[0]:
                    new_h = int(w * self.expected_ratio_range[0])
                    y = max(0, y - (new_h - h) // 2)
                    h = new_h
                elif aspect_ratio > self.expected_ratio_range[1]:
                    new_w = int(h / self.expected_ratio_range[1])
                    x = max(0, x - (new_w - w) // 2)
                    w = new_w
                
                logger.debug(f"   ✅ Valid detection: bbox=({x}, {y}, {w}, {h})")
                # Stabilize dimensions
                return self.stabilize_dimensions((x, y, w, h))
            else:
                logger.debug(f"   ⚠️  Dimensions out of range: w={w}, h={h} (expected w:{self.expected_width_range}, h:{self.expected_height_range})")
        else:
            logger.debug(f"   ❌ No contours found")
        
        # If no detection, clear history and return None
        self.detection_history = []
        self.frames_processed = 0
        self.stable_detection = None
        self.last_color_ratio = 0
        return None

    def get_detection_info(self) -> Dict:
        """Get current detection information."""
        return {
            'detected_color_mode': self.detected_color_mode,
            'stable_detection': self.stable_detection,
            'frames_processed': self.frames_processed,
            'tb_dimensions': {
                'lhs': self.TB_lhs,
                'rhs': self.TB_rhs,
                'top': self.TB_top,
                'bottom': self.TB_bottom,
                'width': self.TB_width,
                'height': self.TB_height
            },
            'color_ratio': self.last_color_ratio
        }

    def save_detection_results(self, video_path: str, output_path: str) -> None:
        """Save detection results to JSON file."""
        # Convert numpy arrays to lists for JSON serialization
        color_ranges_serializable = {}
        for color_name, color_range in self.color_ranges.items():
            color_ranges_serializable[color_name] = {
                'lower': color_range['lower'].tolist(),
                'upper': color_range['upper'].tolist(),
                'description': color_range['description']
            }
        
        results = {
            'video_path': video_path,
            'detection_info': self.get_detection_info(),
            'color_ranges_used': color_ranges_serializable,
            'detection_method': 'generalized_tackle_bag_detector',
            'timestamp': datetime.now().isoformat()
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"💾 Detection results saved to: {output_path}")


def test_detector_on_video(video_path: str, color_mode: str = "auto") -> None:
    """Test the generalized detector on a video."""
    logger.info(f"🎬 Testing generalized detector on: {video_path}")
    logger.info(f"   Color mode: {color_mode}")
    
    # Initialize detector
    detector = GeneralizedTackleBagDetector(color_mode)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"❌ Could not open video: {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    logger.info(f"   📊 Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Test on first 30 frames
    test_frames = min(30, total_frames)
    successful_detections = 0
    
    for frame_num in range(test_frames):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect tackle bag
        tackle_bag = detector.detect_tackle_bag(frame)
        
        if tackle_bag:
            successful_detections += 1
            x, y, w, h = tackle_bag
            logger.info(f"   📊 Frame {frame_num + 1}: Detected bbox ({x}, {y}, {w}, {h})")
        else:
            logger.info(f"   📊 Frame {frame_num + 1}: No detection")
    
    cap.release()
    
    # Calculate success rate
    success_rate = (successful_detections / test_frames) * 100
    logger.info(f"🎉 Test complete!")
    logger.info(f"   📊 Success rate: {success_rate:.1f}% ({successful_detections}/{test_frames})")
    logger.info(f"   🎨 Detected color mode: {detector.detected_color_mode}")
    
    # Save results
    video_name = Path(video_path).stem
    output_path = f"{video_name}_generalized_detection_results.json"
    detector.save_detection_results(video_path, output_path)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Generalized Tackle Bag Detector')
    parser.add_argument('video_path', help='Path to video file')
    parser.add_argument('--color-mode', choices=['auto', 'green', 'red_orange'], default='auto',
                       help='Color detection mode (default: auto)')
    
    args = parser.parse_args()
    
    # Test detector
    test_detector_on_video(args.video_path, args.color_mode)


if __name__ == "__main__":
    main()
