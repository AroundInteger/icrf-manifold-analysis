#!/usr/bin/env python3
"""
Hybrid Tackle Bag Detector

Combines classical CV detection with ML validation for robust tackle bag detection.
Uses adaptive CV detector for primary detection and ML validator for refinement.

Architecture:
- ClassicalCVModule: Primary detection using adaptive HSV + geometric constraints
- MLValidationModule: ML-based validation and false positive filtering
- TemporalStabilization: Kalman filter for position smoothing
"""

import cv2
import numpy as np
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from collections import deque
import json

# Import our modules
from adaptive_tackle_bag_detector import AdaptiveTackleBagDetector
from ml_validator import MLValidator

logger = logging.getLogger(__name__)

class KalmanFilter:
    """Simple Kalman filter for position tracking."""
    
    def __init__(self, initial_state: Tuple[float, float, float, float]):
        """Initialize Kalman filter with initial state (x, y, vx, vy)."""
        self.state = np.array(initial_state, dtype=np.float32)
        self.covariance = np.eye(4, dtype=np.float32) * 1000
        
        # State transition matrix (constant velocity model)
        self.F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # Measurement matrix (observe position only)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        
        # Process noise
        self.Q = np.eye(4, dtype=np.float32) * 0.1
        
        # Measurement noise
        self.R = np.eye(2, dtype=np.float32) * 10
        
        self.initialized = True
    
    def predict(self) -> Tuple[float, float]:
        """Predict next state."""
        if not self.initialized:
            return self.state[0], self.state[1]
        
        # Predict state
        self.state = self.F @ self.state
        self.covariance = self.F @ self.covariance @ self.F.T + self.Q
        
        return self.state[0], self.state[1]
    
    def update(self, measurement: Tuple[float, float]) -> Tuple[float, float]:
        """Update state with measurement."""
        if not self.initialized:
            self.state[:2] = measurement
            self.initialized = True
            return measurement
        
        # Kalman gain
        S = self.H @ self.covariance @ self.H.T + self.R
        K = self.covariance @ self.H.T @ np.linalg.inv(S)
        
        # Update state
        measurement_array = np.array(measurement, dtype=np.float32)
        innovation = measurement_array - self.H @ self.state
        self.state = self.state + K @ innovation
        self.covariance = (np.eye(4) - K @ self.H) @ self.covariance
        
        return self.state[0], self.state[1]


class HybridTackleBagDetector:
    """Hybrid detector combining CV and ML approaches."""
    
    def __init__(self, cv_model_path: Optional[str] = None, 
                 ml_model_path: Optional[str] = None):
        """Initialize hybrid detector with optional pre-trained models."""
        self.cv_model_path = cv_model_path
        self.ml_model_path = ml_model_path
        
        # Initialize components
        self.cv_detector = AdaptiveTackleBagDetector(cv_model_path)
        self.ml_validator = MLValidator(ml_model_path)
        
        # Temporal stabilization
        self.kalman_filter = None
        self.detection_history = deque(maxlen=20)
        self.stable_detection = None
        self.frames_without_detection = 0
        self.max_frames_without_detection = 10
        
        # Performance tracking
        self.detection_count = 0
        self.validation_count = 0
        self.false_positive_count = 0
        
        # Tackle bag properties (for compatibility)
        self.TB_lhs = 0
        self.TB_rhs = 0
        self.TB_top = 0
        self.TB_bottom = 0
        self.TB_width = 0
        self.TB_height = 0
        
        logger.info("🎯 Hybrid Tackle Bag Detector initialized")
        if cv_model_path:
            logger.info(f"   CV model: {cv_model_path}")
        if ml_model_path:
            logger.info(f"   ML model: {ml_model_path}")
    
    def detect(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Main detection method combining CV and ML."""
        # Step 1: Classical CV detection
        cv_detection = self.cv_detector.detect_tackle_bag(frame)
        
        if cv_detection is None:
            self.frames_without_detection += 1
            return self.handle_no_detection()
        
        self.detection_count += 1
        self.frames_without_detection = 0
        
        # Step 2: ML validation
        if self.ml_validator.is_trained:
            ml_confidence = self.ml_validator.validate_detection(frame, cv_detection)
            self.validation_count += 1
            
            # Filter by ML confidence
            if ml_confidence < 0.3:  # ML confidence threshold
                self.false_positive_count += 1
                logger.debug(f"ML validation rejected detection (confidence: {ml_confidence:.3f})")
                return self.handle_no_detection()
            
            logger.debug(f"ML validation passed (confidence: {ml_confidence:.3f})")
        else:
            ml_confidence = 0.5  # Default confidence when no ML model
        
        # Step 3: Temporal stabilization
        stabilized_detection = self.apply_temporal_stabilization(cv_detection)
        
        # Step 4: Update stored properties
        self.update_tackle_bag_properties(stabilized_detection)
        
        return stabilized_detection
    
    def detect_candidates(self, frame: np.ndarray) -> List[Dict]:
        """Detect multiple candidates for ML validation."""
        candidates = []
        
        # Get CV detection
        cv_detection = self.cv_detector.detect_tackle_bag(frame)
        
        if cv_detection is not None:
            candidates.append({
                'bbox': cv_detection,
                'detector': 'cv',
                'confidence': 0.8,  # Default CV confidence
                'color': (0, 255, 0)  # Green
            })
        
        # Could add more detection methods here (e.g., template matching, edge detection)
        
        return candidates
    
    def validate_detections(self, frame: np.ndarray, candidates: List[Dict]) -> List[Dict]:
        """Validate multiple candidates using ML."""
        if not self.ml_validator.is_trained:
            return candidates
        
        validated = self.ml_validator.validate_detections(frame, candidates)
        return validated
    
    def select_best_detection(self, detections: List[Dict]) -> Optional[Dict]:
        """Select best detection from validated candidates."""
        if not detections:
            return None
        
        # Sort by combined confidence
        detections.sort(key=lambda x: x.get('combined_confidence', x.get('confidence', 0)), reverse=True)
        return detections[0]
    
    def apply_temporal_stabilization(self, detection: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """Apply temporal stabilization using Kalman filter."""
        x, y, w, h = detection
        center_x, center_y = x + w/2, y + h/2
        
        # Initialize Kalman filter if needed
        if self.kalman_filter is None:
            self.kalman_filter = KalmanFilter((center_x, center_y, 0, 0))
        
        # Predict next position
        predicted_x, predicted_y = self.kalman_filter.predict()
        
        # Update with measurement
        filtered_x, filtered_y = self.kalman_filter.update((center_x, center_y))
        
        # Convert back to bounding box
        new_x = int(filtered_x - w/2)
        new_y = int(filtered_y - h/2)
        
        # Store in history
        self.detection_history.append((new_x, new_y, w, h))
        
        # Calculate stable detection using history
        if len(self.detection_history) >= 5:
            # Use median for stability
            history_array = np.array(self.detection_history)
            stable_x = int(np.median(history_array[:, 0]))
            stable_y = int(np.median(history_array[:, 1]))
            stable_w = int(np.median(history_array[:, 2]))
            stable_h = int(np.median(history_array[:, 3]))
            
            self.stable_detection = (stable_x, stable_y, stable_w, stable_h)
            return self.stable_detection
        
        return (new_x, new_y, w, h)
    
    def handle_no_detection(self) -> Optional[Tuple[int, int, int, int]]:
        """Handle case when no detection is found."""
        if self.frames_without_detection < self.max_frames_without_detection:
            # Use last stable detection
            if self.stable_detection is not None:
                return self.stable_detection
        
        # Reset Kalman filter after too many frames without detection
        if self.frames_without_detection >= self.max_frames_without_detection:
            self.kalman_filter = None
            self.stable_detection = None
            self.detection_history.clear()
        
        return None
    
    def update_tackle_bag_properties(self, detection: Tuple[int, int, int, int]) -> None:
        """Update stored tackle bag properties."""
        if detection is not None:
            x, y, w, h = detection
            self.TB_lhs = x
            self.TB_rhs = x + w
            self.TB_top = y
            self.TB_bottom = y + h
            self.TB_width = w
            self.TB_height = h
    
    def get_detection_info(self) -> Dict:
        """Get current detection information."""
        return {
            'stable_detection': self.stable_detection,
            'detection_count': self.detection_count,
            'validation_count': self.validation_count,
            'false_positive_count': self.false_positive_count,
            'frames_without_detection': self.frames_without_detection,
            'tb_dimensions': {
                'lhs': self.TB_lhs,
                'rhs': self.TB_rhs,
                'top': self.TB_top,
                'bottom': self.TB_bottom,
                'width': self.TB_width,
                'height': self.TB_height
            },
            'cv_model_loaded': self.cv_detector.model_path is not None,
            'ml_model_loaded': self.ml_validator.is_trained
        }
    
    def get_performance_metrics(self) -> Dict:
        """Get performance metrics."""
        if self.detection_count == 0:
            return {
                'detection_rate': 0.0,
                'false_positive_rate': 0.0,
                'validation_rate': 0.0
            }
        
        detection_rate = self.detection_count / (self.detection_count + self.frames_without_detection)
        false_positive_rate = self.false_positive_count / self.detection_count if self.detection_count > 0 else 0.0
        validation_rate = self.validation_count / self.detection_count if self.detection_count > 0 else 0.0
        
        return {
            'detection_rate': detection_rate,
            'false_positive_rate': false_positive_rate,
            'validation_rate': validation_rate,
            'total_detections': self.detection_count,
            'total_validations': self.validation_count,
            'total_false_positives': self.false_positive_count
        }
    
    def reset_performance_tracking(self) -> None:
        """Reset performance tracking counters."""
        self.detection_count = 0
        self.validation_count = 0
        self.false_positive_count = 0
        self.frames_without_detection = 0
        logger.info("📊 Performance tracking reset")
    
    def save_detection_results(self, video_path: str, output_path: str) -> None:
        """Save detection results to JSON file."""
        results = {
            'video_path': video_path,
            'detection_info': self.get_detection_info(),
            'performance_metrics': self.get_performance_metrics(),
            'detection_method': 'hybrid_tackle_bag_detector',
            'cv_model_path': self.cv_model_path,
            'ml_model_path': self.ml_model_path,
            'timestamp': json.dumps(None)  # Will be set by caller
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"💾 Detection results saved to: {output_path}")
    
    def train_from_annotations(self, annotation_data: List[Dict]) -> None:
        """Train both CV and ML components from annotation data."""
        logger.info("🧠 Training hybrid detector from annotations")
        
        # Train CV detector
        self.cv_detector.learn_parameters_from_annotations(annotation_data)
        
        # Train ML validator
        from utils.data_loader import TackleBagDataLoader
        
        # Create temporary data loader
        loader = TackleBagDataLoader()
        loader.annotations = annotation_data
        
        # Create training data
        X_train, X_test, y_train, y_test = loader.create_feature_data()
        
        if X_train is not None:
            # Train ML model
            metrics = self.ml_validator.train_model(X_train, y_train, X_test, y_test)
            logger.info(f"✅ ML model trained with accuracy: {metrics['test_accuracy']:.3f}")
        else:
            logger.warning("⚠️  Could not create ML training data")
        
        logger.info("✅ Hybrid detector training completed")


def main():
    """Main function for testing hybrid detector."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Hybrid Tackle Bag Detector')
    parser.add_argument('--cv_model', help='CV model path')
    parser.add_argument('--ml_model', help='ML model path')
    parser.add_argument('--test_video', help='Test video path')
    parser.add_argument('--train', action='store_true', help='Train from annotations')
    parser.add_argument('--annotation_dir', default='annotation_data', help='Annotation directory')
    
    args = parser.parse_args()
    
    # Initialize hybrid detector
    detector = HybridTackleBagDetector(args.cv_model, args.ml_model)
    
    if args.train:
        # Training mode
        from utils.data_loader import TackleBagDataLoader
        
        loader = TackleBagDataLoader(args.annotation_dir)
        annotations = loader.load_annotations()
        
        if annotations:
            detector.train_from_annotations(annotations)
            
            # Save models
            if args.cv_model:
                detector.cv_detector.save_parameters(args.cv_model)
            if args.ml_model:
                detector.ml_validator.save_model(args.ml_model)
        else:
            logger.error("❌ No annotations found for training")
    
    if args.test_video:
        # Test mode
        cap = cv2.VideoCapture(args.test_video)
        if not cap.isOpened():
            logger.error(f"❌ Could not open video: {args.test_video}")
            return
        
        logger.info("🎬 Testing hybrid detector on video")
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            detection = detector.detect(frame)
            
            if detection:
                x, y, w, h = detection
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, "Hybrid Detection", (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show performance metrics
            metrics = detector.get_performance_metrics()
            cv2.putText(frame, f"Detection Rate: {metrics['detection_rate']:.2f}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"False Positive Rate: {metrics['false_positive_rate']:.2f}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow("Hybrid Detector Test", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_count += 1
            if frame_count % 30 == 0:
                logger.info(f"   Processed {frame_count} frames")
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Print final metrics
        final_metrics = detector.get_performance_metrics()
        logger.info("📊 Final Performance Metrics:")
        logger.info(f"   Detection Rate: {final_metrics['detection_rate']:.3f}")
        logger.info(f"   False Positive Rate: {final_metrics['false_positive_rate']:.3f}")
        logger.info(f"   Total Detections: {final_metrics['total_detections']}")


if __name__ == "__main__":
    main()
