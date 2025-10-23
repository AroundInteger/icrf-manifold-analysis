#!/usr/bin/env python3
"""
Training Pipeline for Hybrid Tackle Bag Detector

Automated pipeline to train and evaluate the hybrid detector.
Includes data loading, augmentation, train/validation split, and performance metrics.

Usage:
    python train_hybrid_detector.py --annotation_dir annotation_data --output_dir models/
"""

import os
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import numpy as np

# Import our modules
from utils.data_loader import TackleBagDataLoader
from adaptive_tackle_bag_detector import AdaptiveTackleBagDetector
from ml_validator import MLValidator
from hybrid_tackle_bag_detector import HybridTackleBagDetector

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class HybridDetectorTrainer:
    """Training pipeline for hybrid tackle bag detector."""
    
    def __init__(self, annotation_dir: str, output_dir: str):
        """Initialize trainer with data and output directories."""
        self.annotation_dir = annotation_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.data_loader = TackleBagDataLoader(annotation_dir)
        self.hybrid_detector = HybridTackleBagDetector()
        
        # Training results
        self.training_results = {}
        
        logger.info("🎓 Hybrid Detector Trainer initialized")
        logger.info(f"   Annotation directory: {annotation_dir}")
        logger.info(f"   Output directory: {output_dir}")
    
    def load_and_prepare_data(self) -> Tuple[List[Dict], Dict]:
        """Load and prepare training data."""
        logger.info("📊 Loading and preparing training data")
        
        # Load annotations
        annotations = self.data_loader.load_annotations()
        
        if not annotations:
            raise ValueError("No annotations found in the specified directory")
        
        # Analyze data distribution
        data_stats = self.analyze_data_distribution(annotations)
        
        logger.info(f"✅ Loaded {len(annotations)} annotations")
        logger.info(f"   Videos: {data_stats['unique_videos']}")
        logger.info(f"   Detectors: {data_stats['detector_distribution']}")
        logger.info(f"   Frame range: {data_stats['frame_range']}")
        
        return annotations, data_stats
    
    def analyze_data_distribution(self, annotations: List[Dict]) -> Dict:
        """Analyze distribution of annotation data."""
        unique_videos = set()
        detector_counts = {}
        frame_numbers = []
        
        for annotation in annotations:
            unique_videos.add(annotation.get('video_file', ''))
            detector = annotation.get('detector', 'unknown')
            detector_counts[detector] = detector_counts.get(detector, 0) + 1
            frame_numbers.append(annotation.get('frame_number', 0))
        
        return {
            'unique_videos': len(unique_videos),
            'detector_distribution': detector_counts,
            'frame_range': (min(frame_numbers), max(frame_numbers)) if frame_numbers else (0, 0),
            'total_annotations': len(annotations)
        }
    
    def train_cv_detector(self, annotations: List[Dict]) -> Dict:
        """Train the classical CV detector component."""
        logger.info("🎯 Training Classical CV Detector")
        
        # Train CV detector
        self.hybrid_detector.cv_detector.learn_parameters_from_annotations(annotations)
        
        # Save CV model
        cv_model_path = self.output_dir / "adaptive_cv_detector.json"
        self.hybrid_detector.cv_detector.save_parameters(str(cv_model_path))
        
        # Evaluate CV detector
        cv_metrics = self.evaluate_cv_detector(annotations)
        
        logger.info("✅ CV Detector training completed")
        logger.info(f"   Model saved to: {cv_model_path}")
        
        return {
            'model_path': str(cv_model_path),
            'metrics': cv_metrics
        }
    
    def train_ml_validator(self, annotations: List[Dict]) -> Dict:
        """Train the ML validator component."""
        logger.info("🤖 Training ML Validator")
        
        # Create training data
        X_train, X_test, y_train, y_test = self.data_loader.create_feature_data()
        
        if X_train is None:
            raise ValueError("Could not create ML training data")
        
        # Train ML model
        ml_metrics = self.hybrid_detector.ml_validator.train_model(X_train, y_train, X_test, y_test)
        
        # Save ML model
        ml_model_path = self.output_dir / "ml_validator.pkl"
        self.hybrid_detector.ml_validator.save_model(str(ml_model_path))
        
        logger.info("✅ ML Validator training completed")
        logger.info(f"   Model saved to: {ml_model_path}")
        logger.info(f"   Test accuracy: {ml_metrics['test_accuracy']:.3f}")
        
        return {
            'model_path': str(ml_model_path),
            'metrics': ml_metrics
        }
    
    def evaluate_cv_detector(self, annotations: List[Dict]) -> Dict:
        """Evaluate CV detector performance."""
        logger.info("📊 Evaluating CV Detector")
        
        # Simple evaluation: check if learned parameters are reasonable
        cv_detector = self.hybrid_detector.cv_detector
        
        # Check color ranges
        color_range_analysis = {}
        for color, range_dict in cv_detector.color_ranges.items():
            lower = range_dict['lower']
            upper = range_dict['upper']
            color_range_analysis[color] = {
                'h_range': (lower[0], upper[0]),
                's_range': (lower[1], upper[1]),
                'v_range': (lower[2], upper[2])
            }
        
        # Check geometric constraints
        geometric_analysis = {
            'width_range': cv_detector.expected_width_range,
            'height_range': cv_detector.expected_height_range,
            'aspect_ratio_range': cv_detector.expected_ratio_range
        }
        
        return {
            'color_ranges': color_range_analysis,
            'geometric_constraints': geometric_analysis
        }
    
    def evaluate_hybrid_detector(self, test_annotations: List[Dict]) -> Dict:
        """Evaluate the complete hybrid detector."""
        logger.info("🎯 Evaluating Hybrid Detector")
        
        # Initialize hybrid detector with trained models
        cv_model_path = self.output_dir / "adaptive_cv_detector.json"
        ml_model_path = self.output_dir / "ml_validator.pkl"
        
        if not cv_model_path.exists() or not ml_model_path.exists():
            logger.error("❌ Trained models not found")
            return {}
        
        # Create test detector
        test_detector = HybridTackleBagDetector(str(cv_model_path), str(ml_model_path))
        
        # Test on sample annotations
        test_results = {
            'total_tests': 0,
            'successful_detections': 0,
            'false_positives': 0,
            'processing_times': []
        }
        
        # Sample a subset for testing
        test_sample = test_annotations[:min(50, len(test_annotations))]
        
        for annotation in test_sample:
            video_path = annotation.get('video_file', '')
            if not video_path or not os.path.exists(video_path):
                continue
            
            try:
                # Load frame
                import cv2
                cap = cv2.VideoCapture(video_path)
                cap.set(cv2.CAP_PROP_POS_FRAMES, annotation['frame_number'])
                ret, frame = cap.read()
                cap.release()
                
                if not ret:
                    continue
                
                # Test detection
                import time
                start_time = time.time()
                detection = test_detector.detect(frame)
                processing_time = time.time() - start_time
                
                test_results['total_tests'] += 1
                test_results['processing_times'].append(processing_time)
                
                if detection is not None:
                    test_results['successful_detections'] += 1
                    
                    # Check if detection is close to ground truth
                    gt_bbox = annotation['bbox']
                    detected_bbox = detection
                    
                    # Calculate IoU (simplified)
                    iou = self.calculate_iou(gt_bbox, detected_bbox)
                    if iou < 0.3:  # Low IoU threshold
                        test_results['false_positives'] += 1
                
            except Exception as e:
                logger.error(f"❌ Error testing annotation: {e}")
                continue
        
        # Calculate metrics
        if test_results['total_tests'] > 0:
            detection_rate = test_results['successful_detections'] / test_results['total_tests']
            false_positive_rate = test_results['false_positives'] / test_results['total_tests']
            avg_processing_time = np.mean(test_results['processing_times'])
            
            test_results.update({
                'detection_rate': detection_rate,
                'false_positive_rate': false_positive_rate,
                'avg_processing_time': avg_processing_time,
                'fps': 1.0 / avg_processing_time if avg_processing_time > 0 else 0
            })
        
        logger.info("✅ Hybrid Detector evaluation completed")
        if test_results['total_tests'] > 0:
            logger.info(f"   Detection rate: {test_results.get('detection_rate', 0):.3f}")
            logger.info(f"   False positive rate: {test_results.get('false_positive_rate', 0):.3f}")
            logger.info(f"   Processing speed: {test_results.get('fps', 0):.1f} FPS")
        
        return test_results
    
    def calculate_iou(self, bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
        """Calculate Intersection over Union of two bounding boxes."""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Calculate intersection
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        
        # Calculate union
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def run_training_pipeline(self) -> Dict:
        """Run the complete training pipeline."""
        logger.info("🚀 Starting Hybrid Detector Training Pipeline")
        
        # Step 1: Load and prepare data
        annotations, data_stats = self.load_and_prepare_data()
        
        # Step 2: Split data (80/20 for train/test)
        train_annotations, test_annotations = self.split_annotations(annotations, test_size=0.2)
        
        logger.info(f"📊 Data split: {len(train_annotations)} train, {len(test_annotations)} test")
        
        # Step 3: Train CV detector
        cv_results = self.train_cv_detector(train_annotations)
        
        # Step 4: Train ML validator
        ml_results = self.train_ml_validator(train_annotations)
        
        # Step 5: Evaluate hybrid detector
        hybrid_results = self.evaluate_hybrid_detector(test_annotations)
        
        # Step 6: Compile results
        self.training_results = {
            'data_stats': data_stats,
            'cv_detector': cv_results,
            'ml_validator': ml_results,
            'hybrid_detector': hybrid_results,
            'training_timestamp': datetime.now().isoformat(),
            'model_paths': {
                'cv_model': cv_results['model_path'],
                'ml_model': ml_results['model_path']
            }
        }
        
        # Step 7: Save results
        self.save_training_results()
        
        logger.info("🎉 Training pipeline completed successfully!")
        self.print_summary()
        
        return self.training_results
    
    def split_annotations(self, annotations: List[Dict], test_size: float = 0.2) -> Tuple[List[Dict], List[Dict]]:
        """Split annotations into train and test sets."""
        # Group by video to avoid data leakage
        video_groups = {}
        for annotation in annotations:
            video_path = annotation.get('video_file', '')
            if video_path not in video_groups:
                video_groups[video_path] = []
            video_groups[video_path].append(annotation)
        
        # Split videos
        video_list = list(video_groups.keys())
        n_test_videos = max(1, int(len(video_list) * test_size))
        
        # Simple split (could be improved with stratified sampling)
        test_videos = video_list[:n_test_videos]
        train_videos = video_list[n_test_videos:]
        
        # Collect annotations
        train_annotations = []
        test_annotations = []
        
        for video in train_videos:
            train_annotations.extend(video_groups[video])
        
        for video in test_videos:
            test_annotations.extend(video_groups[video])
        
        return train_annotations, test_annotations
    
    def save_training_results(self) -> None:
        """Save training results to file."""
        results_path = self.output_dir / "training_results.json"
        
        with open(results_path, 'w') as f:
            json.dump(self.training_results, f, indent=2)
        
        logger.info(f"💾 Training results saved to: {results_path}")
    
    def print_summary(self) -> None:
        """Print training summary."""
        print("\n" + "="*60)
        print("🎉 HYBRID DETECTOR TRAINING SUMMARY")
        print("="*60)
        
        # Data summary
        data_stats = self.training_results['data_stats']
        print(f"📊 Data Summary:")
        print(f"   Total annotations: {data_stats['total_annotations']}")
        print(f"   Unique videos: {data_stats['unique_videos']}")
        print(f"   Detector distribution: {data_stats['detector_distribution']}")
        
        # CV Detector results
        cv_results = self.training_results['cv_detector']
        print(f"\n🎯 CV Detector:")
        print(f"   Model saved: {cv_results['model_path']}")
        
        # ML Validator results
        ml_results = self.training_results['ml_validator']
        print(f"\n🤖 ML Validator:")
        print(f"   Model saved: {ml_results['model_path']}")
        print(f"   Test accuracy: {ml_results['metrics']['test_accuracy']:.3f}")
        
        # Hybrid Detector results
        hybrid_results = self.training_results['hybrid_detector']
        if hybrid_results:
            print(f"\n🎯 Hybrid Detector:")
            print(f"   Detection rate: {hybrid_results.get('detection_rate', 0):.3f}")
            print(f"   False positive rate: {hybrid_results.get('false_positive_rate', 0):.3f}")
            print(f"   Processing speed: {hybrid_results.get('fps', 0):.1f} FPS")
        
        print(f"\n📁 Models saved in: {self.output_dir}")
        print("="*60)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Train Hybrid Tackle Bag Detector')
    parser.add_argument('--annotation_dir', default='annotation_data', 
                       help='Directory containing annotation files')
    parser.add_argument('--output_dir', default='models', 
                       help='Output directory for trained models')
    parser.add_argument('--test_size', type=float, default=0.2, 
                       help='Test set size (default: 0.2)')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = HybridDetectorTrainer(args.annotation_dir, args.output_dir)
    
    try:
        # Run training pipeline
        results = trainer.run_training_pipeline()
        
        print("\n✅ Training completed successfully!")
        print(f"📁 Models saved in: {args.output_dir}")
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
