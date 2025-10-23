import cv2
import numpy as np
from typing import Tuple, Optional, Dict, List
import json

class EnhancedTackleBagDetector:
    """
    Enhanced tackle bag detector that can distinguish between upright and horizontal orientations.
    This detector is specifically designed for tackle segmentation in long videos.
    """
    
    def __init__(self):
        # Blue color range for tackle bag detection
        self.lower_blue = np.array([100, 50, 100])
        self.upper_blue = np.array([140, 220, 220])
        
        # Morphological operations kernel
        self.kernel = np.ones((10, 10), np.uint8)
        
        # Orientation thresholds
        self.upright_aspect_ratio_min = 2.5  # Minimum aspect ratio for upright
        self.horizontal_aspect_ratio_max = 1.5  # Maximum aspect ratio for horizontal
        
        # Size thresholds (to filter out small detections)
        self.min_area = 5000  # Minimum area in pixels
        self.max_area = 200000  # Maximum area in pixels
        
        # Tracking parameters
        self.previous_detections = []
        self.max_tracking_distance = 100  # Maximum pixel distance for tracking
        
    def detect(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Detect tackle bag and determine its orientation.
        
        Args:
            frame: Input video frame
            
        Returns:
            Dictionary with detection info or None if no detection
        """
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create blue mask
        mask = cv2.inRange(hsv, self.lower_blue, self.upper_blue)
        
        # Apply morphological operations to clean up the mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
            
        # Filter contours by area
        valid_contours = [c for c in contours if self.min_area < cv2.contourArea(c) < self.max_area]
        
        if not valid_contours:
            return None
            
        # Get the largest valid contour
        largest_contour = max(valid_contours, key=cv2.contourArea)
        
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)
        aspect_ratio = h / w if w > 0 else 0
        
        # Determine orientation
        orientation = self._determine_orientation(aspect_ratio, w, h)
        
        # Calculate center point
        center_x = x + w // 2
        center_y = y + h // 2
        
        # Calculate area
        area = cv2.contourArea(largest_contour)
        
        # Create detection result
        detection = {
            'bbox': (x, y, w, h),
            'center': (center_x, center_y),
            'aspect_ratio': aspect_ratio,
            'orientation': orientation,
            'area': area,
            'confidence': self._calculate_confidence(largest_contour, aspect_ratio, area),
            'contour': largest_contour
        }
        
        return detection
    
    def _determine_orientation(self, aspect_ratio: float, width: int, height: int) -> str:
        """
        Determine tackle bag orientation based on aspect ratio and dimensions.
        
        Args:
            aspect_ratio: Height/width ratio
            width: Bounding box width
            height: Bounding box height
            
        Returns:
            'upright', 'horizontal', or 'unknown'
        """
        # Upright: tall and narrow (typical tackle bag standing)
        if aspect_ratio >= self.upright_aspect_ratio_min:
            return 'upright'
        
        # Horizontal: wide and short (tackle bag knocked down)
        elif aspect_ratio <= self.horizontal_aspect_ratio_max:
            return 'horizontal'
        
        # Unknown: in between (could be transitioning or partially visible)
        else:
            return 'unknown'
    
    def _calculate_confidence(self, contour: np.ndarray, aspect_ratio: float, area: float) -> float:
        """
        Calculate detection confidence based on various factors.
        
        Args:
            contour: Detected contour
            aspect_ratio: Height/width ratio
            area: Contour area
            
        Returns:
            Confidence score between 0 and 1
        """
        # Base confidence from contour solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = cv2.contourArea(contour) / hull_area if hull_area > 0 else 0
        
        # Orientation confidence
        if aspect_ratio >= self.upright_aspect_ratio_min:
            orientation_confidence = min(1.0, aspect_ratio / 4.0)  # Higher is better for upright
        elif aspect_ratio <= self.horizontal_aspect_ratio_max:
            orientation_confidence = min(1.0, (1.0 / aspect_ratio) / 2.0)  # Lower is better for horizontal
        else:
            orientation_confidence = 0.5  # Unknown orientation
        
        # Area confidence (prefer medium-sized detections)
        area_confidence = 1.0 - abs(area - 50000) / 100000  # Peak at 50k pixels
        area_confidence = max(0.0, min(1.0, area_confidence))
        
        # Combined confidence
        confidence = (solidity * 0.4 + orientation_confidence * 0.4 + area_confidence * 0.2)
        
        return min(1.0, max(0.0, confidence))
    
    def detect_with_tracking(self, frame: np.ndarray, frame_number: int) -> Optional[Dict]:
        """
        Detect tackle bag with temporal tracking to improve stability.
        
        Args:
            frame: Input video frame
            frame_number: Current frame number
            
        Returns:
            Dictionary with detection info or None
        """
        detection = self.detect(frame)
        
        if detection is None:
            return None
        
        # Add frame number and timestamp
        detection['frame_number'] = frame_number
        
        # Store for tracking
        self.previous_detections.append(detection)
        
        # Keep only recent detections (last 10 frames)
        if len(self.previous_detections) > 10:
            self.previous_detections.pop(0)
        
        return detection
    
    def get_orientation_history(self, window_size: int = 5) -> List[str]:
        """
        Get recent orientation history for temporal analysis.
        
        Args:
            window_size: Number of recent frames to consider
            
        Returns:
            List of recent orientations
        """
        recent_detections = self.previous_detections[-window_size:]
        return [det['orientation'] for det in recent_detections if det is not None]
    
    def is_orientation_stable(self, target_orientation: str, window_size: int = 3) -> bool:
        """
        Check if orientation has been stable for recent frames.
        
        Args:
            target_orientation: Expected orientation ('upright' or 'horizontal')
            window_size: Number of frames to check
            
        Returns:
            True if orientation is stable
        """
        recent_orientations = self.get_orientation_history(window_size)
        
        if len(recent_orientations) < window_size:
            return False
        
        # Check if all recent orientations match target
        return all(orient == target_orientation for orient in recent_orientations)
    
    def draw_detection(self, frame: np.ndarray, detection: Dict) -> np.ndarray:
        """
        Draw detection on frame with orientation-specific colors.
        
        Args:
            frame: Input frame
            detection: Detection dictionary
            
        Returns:
            Frame with detection drawn
        """
        if detection is None:
            return frame
        
        x, y, w, h = detection['bbox']
        orientation = detection['orientation']
        confidence = detection['confidence']
        
        # Choose color based on orientation
        if orientation == 'upright':
            color = (0, 255, 0)  # Green for upright
        elif orientation == 'horizontal':
            color = (0, 0, 255)  # Red for horizontal
        else:
            color = (255, 255, 0)  # Yellow for unknown
        
        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        # Draw center point
        center_x, center_y = detection['center']
        cv2.circle(frame, (center_x, center_y), 5, color, -1)
        
        # Draw orientation label
        label = f"{orientation} ({confidence:.2f})"
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Draw aspect ratio
        aspect_text = f"AR: {detection['aspect_ratio']:.2f}"
        cv2.putText(frame, aspect_text, (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return frame
