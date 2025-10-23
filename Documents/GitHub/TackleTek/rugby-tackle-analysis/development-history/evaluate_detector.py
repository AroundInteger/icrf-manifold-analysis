#!/usr/bin/env python3
"""
Detector Evaluation Script

Comprehensive evaluation of tackle bag detectors with multiple metrics.
Supports evaluation of individual components and the complete hybrid system.

Usage:
    python evaluate_detector.py --detector hybrid --model_dir models/ --test_video video.mp4
"""

import cv2
import numpy as np
import json
import os
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import time
from collections import defaultdict

# Import our detectors
from blue_rectangle_detector import BlueRectangleDetector
from green_tackle_bag_detector import TackleBagDetector as GreenTackleBagDetector
from adaptive_tackle_bag_detector import AdaptiveTackleBagDetector
from hybrid_tackle_bag_detector import HybridTackleBagDetector
from utils.data_loader import TackleBagDataLoader

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DetectorEvaluator:
    """Comprehensive detector evaluation system."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.evaluation_results = {}
        
    def evaluate_detector_on_video(self, detector, video_path: str, 
                                 ground_truth: Optional[List[Dict]] = None,
                                 max_frames: int = 1000) -> Dict:
        """Evaluate detector on a single video."""
        logger.info(f"🎬 Evaluating detector on: {Path(video_path).name}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"❌ Could not open video: {video_path}")
            return {}
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"   📊 Video: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Initialize evaluation metrics
        metrics = {
            'total_frames': 0,
            'detected_frames': 0,
            'processing_times': [],
            'detection_sizes': [],
            'detection_positions': [],
            'frame_metrics': []
        }
        
        # Process frames
        frame_count = 0
        while frame_count < min(max_frames, total_frames):
            ret, frame = cap.read()
            if not ret:
                break
            
            # Measure processing time
            start_time = time.time()
            detection = detector.detect(frame)
            processing_time = time.time() - start_time
            
            metrics['total_frames'] += 1
            metrics['processing_times'].append(processing_time)
            
            frame_metric = {
                'frame_number': frame_count,
                'detection': detection,
                'processing_time': processing_time,
                'ground_truth': None
            }
            
            # Check against ground truth if available
            if ground_truth:
                gt_for_frame = self.find_ground_truth_for_frame(ground_truth, frame_count)
                frame_metric['ground_truth'] = gt_for_frame
                
                if detection and gt_for_frame:
                    iou = self.calculate_iou(detection, gt_for_frame['bbox'])
                    frame_metric['iou'] = iou
                elif detection and not gt_for_frame:
                    frame_metric['false_positive'] = True
                elif not detection and gt_for_frame:
                    frame_metric['false_negative'] = True
            
            if detection:
                metrics['detected_frames'] += 1
                x, y, w, h = detection
                metrics['detection_sizes'].append((w, h))
                metrics['detection_positions'].append((x, y))
            
            metrics['frame_metrics'].append(frame_metric)
            
            frame_count += 1
            
            if frame_count % 100 == 0:
                logger.info(f"   Processed {frame_count} frames")
        
        cap.release()
        
        # Calculate summary metrics
        summary_metrics = self.calculate_summary_metrics(metrics)
        metrics.update(summary_metrics)
        
        logger.info(f"✅ Evaluation completed:")
        logger.info(f"   Detection rate: {summary_metrics['detection_rate']:.3f}")
        logger.info(f"   Avg processing time: {summary_metrics['avg_processing_time']:.3f}s")
        logger.info(f"   FPS: {summary_metrics['fps']:.1f}")
        
        return metrics
    
    def find_ground_truth_for_frame(self, ground_truth: List[Dict], frame_number: int) -> Optional[Dict]:
        """Find ground truth annotation for specific frame."""
        for annotation in ground_truth:
            if annotation.get('frame_number') == frame_number:
                return annotation
        return None
    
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
    
    def calculate_summary_metrics(self, metrics: Dict) -> Dict:
        """Calculate summary metrics from frame-level data."""
        total_frames = metrics['total_frames']
        detected_frames = metrics['detected_frames']
        
        # Basic metrics
        detection_rate = detected_frames / total_frames if total_frames > 0 else 0.0
        avg_processing_time = np.mean(metrics['processing_times']) if metrics['processing_times'] else 0.0
        fps = 1.0 / avg_processing_time if avg_processing_time > 0 else 0.0
        
        # Size statistics
        if metrics['detection_sizes']:
            sizes = np.array(metrics['detection_sizes'])
            avg_width = np.mean(sizes[:, 0])
            avg_height = np.mean(sizes[:, 1])
            avg_aspect_ratio = np.mean(sizes[:, 1] / sizes[:, 0])
        else:
            avg_width = avg_height = avg_aspect_ratio = 0.0
        
        # Position statistics
        if metrics['detection_positions']:
            positions = np.array(metrics['detection_positions'])
            avg_x = np.mean(positions[:, 0])
            avg_y = np.mean(positions[:, 1])
        else:
            avg_x = avg_y = 0.0
        
        # Ground truth metrics
        frame_metrics = metrics['frame_metrics']
        ious = [fm.get('iou', 0) for fm in frame_metrics if 'iou' in fm]
        false_positives = sum(1 for fm in frame_metrics if fm.get('false_positive', False))
        false_negatives = sum(1 for fm in frame_metrics if fm.get('false_negative', False))
        
        avg_iou = np.mean(ious) if ious else 0.0
        precision = (detected_frames - false_positives) / detected_frames if detected_frames > 0 else 0.0
        recall = (detected_frames - false_negatives) / total_frames if total_frames > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'detection_rate': detection_rate,
            'avg_processing_time': avg_processing_time,
            'fps': fps,
            'avg_width': avg_width,
            'avg_height': avg_height,
            'avg_aspect_ratio': avg_aspect_ratio,
            'avg_x_position': avg_x,
            'avg_y_position': avg_y,
            'avg_iou': avg_iou,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'false_positives': false_positives,
            'false_negatives': false_negatives
        }
    
    def compare_detectors(self, detectors: Dict[str, any], video_path: str, 
                         ground_truth: Optional[List[Dict]] = None) -> Dict:
        """Compare multiple detectors on the same video."""
        logger.info("🔄 Comparing multiple detectors")
        
        comparison_results = {}
        
        for detector_name, detector in detectors.items():
            logger.info(f"   Testing {detector_name}")
            results = self.evaluate_detector_on_video(detector, video_path, ground_truth)
            comparison_results[detector_name] = results
        
        # Create comparison summary
        comparison_summary = self.create_comparison_summary(comparison_results)
        
        return {
            'individual_results': comparison_results,
            'comparison_summary': comparison_summary
        }
    
    def create_comparison_summary(self, results: Dict) -> Dict:
        """Create summary comparison of multiple detectors."""
        summary = {}
        
        # Extract key metrics for comparison
        metrics_to_compare = [
            'detection_rate', 'fps', 'avg_iou', 'precision', 'recall', 'f1_score'
        ]
        
        for metric in metrics_to_compare:
            metric_values = {}
            for detector_name, result in results.items():
                if metric in result:
                    metric_values[detector_name] = result[metric]
            
            if metric_values:
                # Find best performer
                best_detector = max(metric_values, key=metric_values.get)
                best_value = metric_values[best_detector]
                
                summary[metric] = {
                    'best_detector': best_detector,
                    'best_value': best_value,
                    'all_values': metric_values
                }
        
        return summary
    
    def evaluate_on_annotation_data(self, detector, annotation_data: List[Dict]) -> Dict:
        """Evaluate detector using annotation data as ground truth."""
        logger.info("📊 Evaluating detector on annotation data")
        
        # Group by video
        video_groups = defaultdict(list)
        for annotation in annotation_data:
            video_path = annotation.get('video_file', '')
            if video_path:
                video_groups[video_path].append(annotation)
        
        all_results = []
        
        for video_path, annotations in video_groups.items():
            if os.path.exists(video_path):
                logger.info(f"   Evaluating on: {Path(video_path).name}")
                results = self.evaluate_detector_on_video(detector, video_path, annotations)
                results['video_path'] = video_path
                all_results.append(results)
            else:
                logger.warning(f"   Video not found: {video_path}")
        
        # Aggregate results
        if all_results:
            aggregated = self.aggregate_results(all_results)
            return aggregated
        else:
            logger.error("❌ No valid videos found for evaluation")
            return {}
    
    def aggregate_results(self, results_list: List[Dict]) -> Dict:
        """Aggregate results from multiple videos."""
        if not results_list:
            return {}
        
        # Aggregate metrics
        total_frames = sum(r.get('total_frames', 0) for r in results_list)
        total_detected = sum(r.get('detected_frames', 0) for r in results_list)
        
        # Average metrics
        avg_metrics = {}
        metric_keys = ['detection_rate', 'fps', 'avg_iou', 'precision', 'recall', 'f1_score']
        
        for key in metric_keys:
            values = [r.get(key, 0) for r in results_list if key in r]
            if values:
                avg_metrics[key] = np.mean(values)
        
        return {
            'total_videos': len(results_list),
            'total_frames': total_frames,
            'total_detected_frames': total_detected,
            'overall_detection_rate': total_detected / total_frames if total_frames > 0 else 0.0,
            'average_metrics': avg_metrics,
            'individual_results': results_list
        }
    
    def save_evaluation_results(self, results: Dict, output_path: str) -> None:
        """Save evaluation results to file."""
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"💾 Evaluation results saved to: {output_path}")
    
    def print_evaluation_summary(self, results: Dict) -> None:
        """Print evaluation summary."""
        print("\n" + "="*60)
        print("📊 DETECTOR EVALUATION SUMMARY")
        print("="*60)
        
        if 'individual_results' in results:
            # Comparison results
            for detector_name, result in results['individual_results'].items():
                print(f"\n🎯 {detector_name.upper()}:")
                print(f"   Detection Rate: {result.get('detection_rate', 0):.3f}")
                print(f"   FPS: {result.get('fps', 0):.1f}")
                print(f"   Avg IoU: {result.get('avg_iou', 0):.3f}")
                print(f"   Precision: {result.get('precision', 0):.3f}")
                print(f"   Recall: {result.get('recall', 0):.3f}")
                print(f"   F1 Score: {result.get('f1_score', 0):.3f}")
        
        elif 'overall_detection_rate' in results:
            # Aggregated results
            print(f"📊 Overall Results:")
            print(f"   Total Videos: {results.get('total_videos', 0)}")
            print(f"   Total Frames: {results.get('total_frames', 0)}")
            print(f"   Overall Detection Rate: {results.get('overall_detection_rate', 0):.3f}")
            
            avg_metrics = results.get('average_metrics', {})
            for metric, value in avg_metrics.items():
                print(f"   Avg {metric.replace('_', ' ').title()}: {value:.3f}")
        
        else:
            # Single detector results
            print(f"🎯 Detector Results:")
            print(f"   Detection Rate: {results.get('detection_rate', 0):.3f}")
            print(f"   FPS: {results.get('fps', 0):.1f}")
            print(f"   Avg IoU: {results.get('avg_iou', 0):.3f}")
            print(f"   Precision: {results.get('precision', 0):.3f}")
            print(f"   Recall: {results.get('recall', 0):.3f}")
            print(f"   F1 Score: {results.get('f1_score', 0):.3f}")
        
        print("="*60)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Evaluate Tackle Bag Detectors')
    parser.add_argument('--detector', choices=['blue', 'green', 'adaptive', 'hybrid'], 
                       required=True, help='Detector type to evaluate')
    parser.add_argument('--model_dir', default='models', help='Directory containing trained models')
    parser.add_argument('--test_video', help='Test video path')
    parser.add_argument('--annotation_dir', help='Annotation directory for ground truth evaluation')
    parser.add_argument('--output', help='Output file for results')
    parser.add_argument('--compare', action='store_true', help='Compare multiple detectors')
    parser.add_argument('--max_frames', type=int, default=1000, help='Maximum frames to process')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = DetectorEvaluator()
    
    # Initialize detector
    detector = None
    if args.detector == 'blue':
        detector = BlueRectangleDetector()
    elif args.detector == 'green':
        detector = GreenTackleBagDetector()
    elif args.detector == 'adaptive':
        cv_model_path = os.path.join(args.model_dir, 'adaptive_cv_detector.json')
        detector = AdaptiveTackleBagDetector(cv_model_path)
    elif args.detector == 'hybrid':
        cv_model_path = os.path.join(args.model_dir, 'adaptive_cv_detector.json')
        ml_model_path = os.path.join(args.model_dir, 'ml_validator.pkl')
        detector = HybridTackleBagDetector(cv_model_path, ml_model_path)
    
    if detector is None:
        logger.error("❌ Could not initialize detector")
        return
    
    # Load ground truth if available
    ground_truth = None
    if args.annotation_dir:
        loader = TackleBagDataLoader(args.annotation_dir)
        ground_truth = loader.load_annotations()
        logger.info(f"📊 Loaded {len(ground_truth)} ground truth annotations")
    
    # Run evaluation
    if args.compare:
        # Compare multiple detectors
        detectors = {
            'blue': BlueRectangleDetector(),
            'green': GreenTackleBagDetector()
        }
        
        if os.path.exists(os.path.join(args.model_dir, 'adaptive_cv_detector.json')):
            detectors['adaptive'] = AdaptiveTackleBagDetector(
                os.path.join(args.model_dir, 'adaptive_cv_detector.json')
            )
        
        if (os.path.exists(os.path.join(args.model_dir, 'adaptive_cv_detector.json')) and
            os.path.exists(os.path.join(args.model_dir, 'ml_validator.pkl'))):
            detectors['hybrid'] = HybridTackleBagDetector(
                os.path.join(args.model_dir, 'adaptive_cv_detector.json'),
                os.path.join(args.model_dir, 'ml_validator.pkl')
            )
        
        if args.test_video:
            results = evaluator.compare_detectors(detectors, args.test_video, ground_truth)
        else:
            logger.error("❌ Test video required for comparison")
            return
    
    elif args.annotation_dir and ground_truth:
        # Evaluate on annotation data
        results = evaluator.evaluate_on_annotation_data(detector, ground_truth)
    
    elif args.test_video:
        # Evaluate on single video
        results = evaluator.evaluate_detector_on_video(detector, args.test_video, ground_truth, args.max_frames)
    
    else:
        logger.error("❌ Please specify either --test_video or --annotation_dir")
        return
    
    # Print results
    evaluator.print_evaluation_summary(results)
    
    # Save results
    if args.output:
        evaluator.save_evaluation_results(results, args.output)
    else:
        # Auto-save
        output_path = f"evaluation_results_{args.detector}_{int(time.time())}.json"
        evaluator.save_evaluation_results(results, output_path)


if __name__ == "__main__":
    main()
