#!/usr/bin/env python3
"""
ML-Based Validation Module for Tackle Bag Detection

Lightweight classifier to validate/refine classical CV detections.
Uses Random Forest on hand-crafted features for fast, interpretable validation.

Alternative implementations available for CNN and transfer learning.
"""

import cv2
import numpy as np
import pickle
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

logger = logging.getLogger(__name__)

class MLValidator:
    """ML-based validator for tackle bag detections."""
    
    def __init__(self, model_path: Optional[str] = None):
        """Initialize ML validator with optional pre-trained model."""
        self.model_path = model_path
        self.model = None
        self.feature_extractor = TackleBagFeatureExtractor()
        self.is_trained = False
        
        # Load pre-trained model if available
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        
        logger.info("🤖 ML Validator initialized")
        if model_path:
            logger.info(f"   Loaded model from: {model_path}")
        else:
            logger.info("   No model loaded (training mode)")
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extract features from image region using the same method as training."""
        # Use the same feature extraction as data loader (60 features)
        features = []
        
        # Color histogram features
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # HSV histograms
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256])
        
        features.extend(h_hist.flatten())
        features.extend(s_hist.flatten())
        features.extend(v_hist.flatten())
        
        # Texture features (LBP-like)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Edge features
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features.append(edge_density)
        
        # Local binary pattern approximation
        lbp = self.compute_lbp(gray)
        lbp_hist = cv2.calcHist([lbp], [0], None, [8], [0, 256])
        features.extend(lbp_hist.flatten())
        
        # Statistical features (match data loader exactly)
        features.extend([
            np.mean(gray),
            np.std(gray),
            np.var(gray)
        ])
        
        return np.array(features, dtype=np.float32)
    
    def compute_lbp(self, image: np.ndarray) -> np.ndarray:
        """Compute Local Binary Pattern approximation."""
        # Simple LBP approximation
        lbp = np.zeros_like(image)
        for i in range(1, image.shape[0] - 1):
            for j in range(1, image.shape[1] - 1):
                center = image[i, j]
                code = 0
                code |= (image[i-1, j-1] >= center) << 7
                code |= (image[i-1, j] >= center) << 6
                code |= (image[i-1, j+1] >= center) << 5
                code |= (image[i, j+1] >= center) << 4
                code |= (image[i+1, j+1] >= center) << 3
                code |= (image[i+1, j] >= center) << 2
                code |= (image[i+1, j-1] >= center) << 1
                code |= (image[i, j-1] >= center) << 0
                lbp[i, j] = code
        return lbp
    
    def validate_detection(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
        """Validate a detection and return confidence score."""
        if self.model is None:
            logger.warning("⚠️  No model loaded, returning default confidence")
            return 0.5
        
        # Extract region
        x, y, w, h = bbox
        
        # Ensure bounds
        x = max(0, min(x, frame.shape[1] - 1))
        y = max(0, min(y, frame.shape[0] - 1))
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)
        
        if w <= 0 or h <= 0:
            return 0.0
        
        # Crop region
        region = frame[y:y+h, x:x+w]
        
        # Resize to standard size
        region_resized = cv2.resize(region, (64, 64))
        
        # Extract features
        features = self.extract_features(region_resized)
        
        # Predict confidence
        confidence = self.model.predict_proba([features])[0][1]  # Probability of positive class
        
        return confidence
    
    def validate_detections(self, frame: np.ndarray, detections: List[Dict]) -> List[Dict]:
        """Validate multiple detections and return filtered results."""
        validated_detections = []
        
        for detection in detections:
            bbox = detection['bbox']
            confidence = self.validate_detection(frame, bbox)
            
            # Add confidence to detection
            detection['ml_confidence'] = confidence
            detection['combined_confidence'] = detection.get('confidence', 0.5) * confidence
            
            # Filter by confidence threshold
            if confidence > 0.3:  # Minimum ML confidence threshold
                validated_detections.append(detection)
        
        # Sort by combined confidence
        validated_detections.sort(key=lambda x: x['combined_confidence'], reverse=True)
        
        return validated_detections
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray, 
                   X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Train Random Forest model."""
        logger.info("🧠 Training Random Forest model")
        
        # Initialize Random Forest
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        # Train model
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        # Predictions for detailed metrics
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'train_accuracy': train_score,
            'test_accuracy': test_score,
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
        
        self.is_trained = True
        
        logger.info(f"✅ Model training completed:")
        logger.info(f"   Train accuracy: {train_score:.3f}")
        logger.info(f"   Test accuracy: {test_score:.3f}")
        
        return metrics
    
    def save_model(self, output_path: str) -> None:
        """Save trained model to file."""
        if self.model is None:
            logger.error("❌ No model to save")
            return
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save model using joblib (better for sklearn models)
        joblib.dump(self.model, output_path)
        
        logger.info(f"💾 Model saved to: {output_path}")
    
    def load_model(self, model_path: str) -> None:
        """Load trained model from file."""
        try:
            self.model = joblib.load(model_path)
            self.is_trained = True
            logger.info("✅ Model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            self.model = None
            self.is_trained = False


class TackleBagFeatureExtractor:
    """Feature extractor for tackle bag regions."""
    
    def __init__(self):
        """Initialize feature extractor."""
        self.feature_names = []
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extract comprehensive features from image."""
        features = []
        
        # Color features
        color_features = self.extract_color_features(image)
        features.extend(color_features)
        
        # Texture features
        texture_features = self.extract_texture_features(image)
        features.extend(texture_features)
        
        # Shape features
        shape_features = self.extract_shape_features(image)
        features.extend(shape_features)
        
        # Edge features
        edge_features = self.extract_edge_features(image)
        features.extend(edge_features)
        
        return np.array(features, dtype=np.float32)
    
    def extract_color_features(self, image: np.ndarray) -> List[float]:
        """Extract color-based features."""
        features = []
        
        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # HSV histograms
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256])
        
        features.extend(h_hist.flatten())
        features.extend(s_hist.flatten())
        features.extend(v_hist.flatten())
        
        # Color statistics
        for channel in range(3):  # BGR
            channel_data = image[:, :, channel].flatten()
            features.extend([
                np.mean(channel_data),
                np.std(channel_data),
                np.var(channel_data),
                np.median(channel_data)
            ])
        
        # Dominant colors (simplified)
        dominant_colors = self.get_dominant_colors(image, k=3)
        features.extend(dominant_colors.flatten())
        
        return features
    
    def extract_texture_features(self, image: np.ndarray) -> List[float]:
        """Extract texture-based features."""
        features = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Local Binary Pattern approximation
        lbp = self.compute_lbp(gray)
        lbp_hist = cv2.calcHist([lbp], [0], None, [8], [0, 256])
        features.extend(lbp_hist.flatten())
        
        # Gabor filter responses
        gabor_features = self.compute_gabor_features(gray)
        features.extend(gabor_features)
        
        # Gray-level co-occurrence matrix features (simplified)
        glcm_features = self.compute_glcm_features(gray)
        features.extend(glcm_features)
        
        return features
    
    def extract_shape_features(self, image: np.ndarray) -> List[float]:
        """Extract shape-based features."""
        features = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Find contours
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Shape features
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            # Aspect ratio
            x, y, w, h = cv2.boundingRect(largest_contour)
            aspect_ratio = h / w if w > 0 else 0
            
            # Circularity
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            
            # Solidity
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            
            features.extend([area, perimeter, aspect_ratio, circularity, solidity])
        else:
            features.extend([0, 0, 0, 0, 0])
        
        return features
    
    def extract_edge_features(self, image: np.ndarray) -> List[float]:
        """Extract edge-based features."""
        features = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Edge density
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features.append(edge_density)
        
        # Edge orientation histogram
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Gradient magnitude and direction
        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        direction = np.arctan2(sobel_y, sobel_x)
        
        # Direction histogram
        direction_hist = np.histogram(direction.flatten(), bins=8, range=(-np.pi, np.pi))[0]
        features.extend(direction_hist)
        
        # Average gradient magnitude
        features.append(np.mean(magnitude))
        
        return features
    
    def compute_lbp(self, image: np.ndarray) -> np.ndarray:
        """Compute Local Binary Pattern."""
        lbp = np.zeros_like(image)
        
        for i in range(1, image.shape[0] - 1):
            for j in range(1, image.shape[1] - 1):
                center = image[i, j]
                binary_string = ""
                
                # 8-neighborhood
                neighbors = [
                    image[i-1, j-1], image[i-1, j], image[i-1, j+1],
                    image[i, j+1], image[i+1, j+1], image[i+1, j],
                    image[i+1, j-1], image[i, j-1]
                ]
                
                for neighbor in neighbors:
                    binary_string += "1" if neighbor >= center else "0"
                
                lbp[i, j] = int(binary_string, 2)
        
        return lbp
    
    def compute_gabor_features(self, image: np.ndarray) -> List[float]:
        """Compute Gabor filter features."""
        features = []
        
        # Gabor filter parameters
        orientations = [0, 45, 90, 135]  # degrees
        frequencies = [0.1, 0.3]
        
        for orientation in orientations:
            for frequency in frequencies:
                # Create Gabor kernel
                kernel = cv2.getGaborKernel((21, 21), 5, np.radians(orientation), 
                                          2*np.pi*frequency, 0.5, 0, ktype=cv2.CV_32F)
                
                # Apply filter
                filtered = cv2.filter2D(image, cv2.CV_8UC3, kernel)
                
                # Extract statistics
                features.extend([
                    np.mean(filtered),
                    np.std(filtered),
                    np.var(filtered)
                ])
        
        return features
    
    def compute_glcm_features(self, image: np.ndarray) -> List[float]:
        """Compute simplified GLCM features."""
        features = []
        
        # Simplified GLCM computation
        # For full implementation, use scikit-image's graycomatrix
        
        # Convert to 8 levels for simplified GLCM
        image_8bit = (image // 32) * 32
        
        # Compute co-occurrence for horizontal direction
        glcm = np.zeros((8, 8), dtype=np.float32)
        
        for i in range(image_8bit.shape[0]):
            for j in range(image_8bit.shape[1] - 1):
                pixel1 = image_8bit[i, j] // 32
                pixel2 = image_8bit[i, j + 1] // 32
                if 0 <= pixel1 < 8 and 0 <= pixel2 < 8:
                    glcm[pixel1, pixel2] += 1
        
        # Normalize
        glcm = glcm / np.sum(glcm)
        
        # Extract features
        features.extend([
            np.sum(glcm * np.arange(8)[:, np.newaxis]),  # Mean
            np.sum(glcm * (np.arange(8)[:, np.newaxis] - np.sum(glcm * np.arange(8)[:, np.newaxis]))**2),  # Variance
            np.sum(glcm**2),  # Energy
            -np.sum(glcm * np.log(glcm + 1e-10))  # Entropy
        ])
        
        return features
    
    def get_dominant_colors(self, image: np.ndarray, k: int = 3) -> np.ndarray:
        """Get dominant colors using simplified k-means."""
        # Reshape image
        data = image.reshape(-1, 3)
        
        # Simple k-means approximation
        # For full implementation, use sklearn.cluster.KMeans
        
        # Initialize centroids randomly
        centroids = data[np.random.choice(data.shape[0], k, replace=False)]
        
        # Simple iteration
        for _ in range(10):
            # Assign points to nearest centroid
            distances = np.sqrt(((data - centroids[:, np.newaxis])**2).sum(axis=2))
            labels = np.argmin(distances, axis=0)
            
            # Update centroids
            new_centroids = np.array([data[labels == i].mean(axis=0) for i in range(k)])
            
            # Check convergence
            if np.allclose(centroids, new_centroids):
                break
            centroids = new_centroids
        
        return centroids


def main():
    """Main function for testing ML validator."""
    import argparse
    
    parser = argparse.ArgumentParser(description='ML Validator for Tackle Bag Detection')
    parser.add_argument('--train', action='store_true', help='Train model from data')
    parser.add_argument('--annotation_dir', default='annotation_data', help='Annotation directory')
    parser.add_argument('--model_path', default='models/ml_validator.pkl', help='Model path')
    parser.add_argument('--test_image', help='Test image path')
    
    args = parser.parse_args()
    
    # Initialize validator
    validator = MLValidator()
    
    if args.train:
        # Training mode
        from utils.data_loader import TackleBagDataLoader
        
        loader = TackleBagDataLoader(args.annotation_dir)
        X_train, X_test, y_train, y_test = loader.create_feature_data()
        
        if X_train is not None:
            # Train model
            metrics = validator.train_model(X_train, y_train, X_test, y_test)
            
            # Save model
            validator.save_model(args.model_path)
            
            # Print metrics
            print("\n📊 Training Results:")
            print(f"Train Accuracy: {metrics['train_accuracy']:.3f}")
            print(f"Test Accuracy: {metrics['test_accuracy']:.3f}")
            print("\nClassification Report:")
            print(classification_report(y_test, validator.model.predict(X_test)))
        else:
            logger.error("❌ Could not create training data")
    
    if args.test_image:
        # Test mode
        if not validator.is_trained:
            logger.error("❌ No trained model available")
            return
        
        image = cv2.imread(args.test_image)
        if image is None:
            logger.error(f"❌ Could not load image: {args.test_image}")
            return
        
        # Test with a sample bounding box (center of image)
        h, w = image.shape[:2]
        bbox = (w//4, h//4, w//2, h//2)
        
        confidence = validator.validate_detection(image, bbox)
        print(f"Confidence for test region: {confidence:.3f}")


if __name__ == "__main__":
    main()
