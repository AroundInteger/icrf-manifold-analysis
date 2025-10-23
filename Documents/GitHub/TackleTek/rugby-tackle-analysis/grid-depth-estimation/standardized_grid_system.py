#!/usr/bin/env python3
"""
Standardized Grid-Based Depth Estimation System
Based on the EGriDTBP Dynamics Package implementation.

This system provides:
1. Tackle bag-based calibration for pixel-to-meter conversion
2. Grid coordinate system with reference point (2755, 1678)
3. Depth plane assumption (tackler and tackle bag in same plane)
4. Foot-floor contact point alignment with tackle bag bottom
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass

@dataclass
class GridCalibration:
    """Grid calibration parameters."""
    reference_point: Tuple[int, int]  # (2755, 1678) - Grid origin
    tackle_bag_height_cm: float = 135.0  # Standard tackle bag height
    tackle_bag_width_cm: float = 46.0   # Standard tackle bag width
    grid_spacing_cm: float = 50.0       # 0.5m grid spacing
    pixel_size_cm: float = 0.0          # Calculated from tackle bag
    pixel_spacing: int = 0              # Grid spacing in pixels
    tackle_bag_center: Tuple[int, int] = (0, 0)  # Tackle bag center
    tackle_bag_bottom: int = 0          # Tackle bag bottom Y coordinate

class StandardizedGridSystem:
    """
    Standardized grid-based depth estimation system.
    
    Key Features:
    - Tackle bag calibration (135cm height standard)
    - Grid coordinate system with reference point
    - Depth plane assumption for consistent measurements
    - Foot-floor contact point alignment
    """
    
    def __init__(self, 
                 reference_point: Tuple[int, int] = (2755, 1678),
                 tackle_bag_height_cm: float = 135.0,
                 grid_spacing_cm: float = 50.0):
        """
        Initialize the standardized grid system.
        
        Args:
            reference_point: Grid origin point (x, y)
            tackle_bag_height_cm: Standard tackle bag height in cm
            grid_spacing_cm: Grid spacing in cm (default 50cm = 0.5m)
        """
        self.calibration = GridCalibration(
            reference_point=reference_point,
            tackle_bag_height_cm=tackle_bag_height_cm,
            grid_spacing_cm=grid_spacing_cm
        )
        
        # Calibration status
        self.is_calibrated = False
        self.calibration_frames = []
        
    def calibrate_from_tackle_bag(self, tackle_bag_detections: List[Tuple[int, int, int, int]]) -> bool:
        """
        Calibrate the grid system using tackle bag detections.
        
        Args:
            tackle_bag_detections: List of (x, y, w, h) detections
            
        Returns:
            True if calibration successful
        """
        if not tackle_bag_detections:
            return False
        
        # Calculate average tackle bag dimensions
        sum_x, sum_y, sum_w, sum_h = 0, 0, 0, 0
        valid_detections = 0
        
        for x, y, w, h in tackle_bag_detections:
            if w > 0 and h > 0:  # Valid detection
                sum_x += x
                sum_y += y
                sum_w += w
                sum_h += h
                valid_detections += 1
        
        if valid_detections == 0:
            return False
        
        # Calculate average dimensions
        avg_x = sum_x // valid_detections
        avg_y = sum_y // valid_detections
        avg_w = sum_w // valid_detections
        avg_h = sum_h // valid_detections
        
        # Calculate pixel-to-cm conversion
        self.calibration.pixel_size_cm = self.calibration.tackle_bag_height_cm / avg_h
        self.calibration.pixel_spacing = int(self.calibration.grid_spacing_cm / self.calibration.pixel_size_cm)
        
        # Set tackle bag position
        self.calibration.tackle_bag_center = (avg_x + avg_w // 2, avg_y + avg_h // 2)
        self.calibration.tackle_bag_bottom = avg_y + avg_h
        
        self.is_calibrated = True
        return True
    
    def calibrate_from_single_detection(self, x: int, y: int, w: int, h: int) -> bool:
        """
        Calibrate from a single tackle bag detection.
        
        Args:
            x, y, w, h: Tackle bag bounding box
            
        Returns:
            True if calibration successful
        """
        return self.calibrate_from_tackle_bag([(x, y, w, h)])
    
    def pixel_to_meters(self, pixel_distance: float) -> float:
        """
        Convert pixel distance to meters.
        
        Args:
            pixel_distance: Distance in pixels
            
        Returns:
            Distance in meters
        """
        if not self.is_calibrated:
            raise ValueError("Grid system not calibrated")
        
        return (pixel_distance * self.calibration.pixel_size_cm) / 100.0
    
    def meters_to_pixels(self, meter_distance: float) -> float:
        """
        Convert meter distance to pixels.
        
        Args:
            meter_distance: Distance in meters
            
        Returns:
            Distance in pixels
        """
        if not self.is_calibrated:
            raise ValueError("Grid system not calibrated")
        
        return (meter_distance * 100.0) / self.calibration.pixel_size_cm
    
    def get_grid_coordinates(self, pixel_x: int, pixel_y: int) -> Tuple[float, float]:
        """
        Convert pixel coordinates to grid coordinates (meters from reference point).
        
        Args:
            pixel_x, pixel_y: Pixel coordinates
            
        Returns:
            (x_meters, y_meters) from reference point
        """
        if not self.is_calibrated:
            raise ValueError("Grid system not calibrated")
        
        ref_x, ref_y = self.calibration.reference_point
        
        # Calculate offset from reference point
        dx_pixels = pixel_x - ref_x
        dy_pixels = pixel_y - ref_y
        
        # Convert to meters
        dx_meters = self.pixel_to_meters(dx_pixels)
        dy_meters = self.pixel_to_meters(dy_pixels)
        
        return dx_meters, dy_meters
    
    def get_distance_from_reference(self, pixel_x: int, pixel_y: int) -> float:
        """
        Calculate distance from reference point in meters.
        
        Args:
            pixel_x, pixel_y: Pixel coordinates
            
        Returns:
            Distance in meters
        """
        dx_meters, dy_meters = self.get_grid_coordinates(pixel_x, pixel_y)
        return np.sqrt(dx_meters**2 + dy_meters**2)
    
    def get_distance_from_tackle_bag(self, pixel_x: int, pixel_y: int) -> float:
        """
        Calculate distance from tackle bag center in meters.
        
        Args:
            pixel_x, pixel_y: Pixel coordinates
            
        Returns:
            Distance in meters
        """
        if not self.is_calibrated:
            raise ValueError("Grid system not calibrated")
        
        tb_x, tb_y = self.calibration.tackle_bag_center
        
        # Calculate pixel distance
        dx_pixels = pixel_x - tb_x
        dy_pixels = pixel_y - tb_y
        pixel_distance = np.sqrt(dx_pixels**2 + dy_pixels**2)
        
        # Convert to meters
        return self.pixel_to_meters(pixel_distance)
    
    def is_foot_on_ground(self, foot_y: int, tolerance_pixels: int = 10) -> bool:
        """
        Check if foot is in contact with ground based on tackle bag bottom alignment.
        
        Args:
            foot_y: Foot Y coordinate
            tolerance_pixels: Tolerance for ground contact detection
            
        Returns:
            True if foot appears to be on ground
        """
        if not self.is_calibrated:
            return False
        
        # Check if foot is near tackle bag bottom (ground level)
        return abs(foot_y - self.calibration.tackle_bag_bottom) <= tolerance_pixels
    
    def get_ground_contact_point(self, foot_x: int, foot_y: int) -> Tuple[int, int]:
        """
        Project foot position to ground contact point.
        
        Args:
            foot_x, foot_y: Foot pixel coordinates
            
        Returns:
            Ground contact point (x, y)
        """
        if not self.is_calibrated:
            return foot_x, foot_y
        
        # Project foot to ground level (tackle bag bottom)
        ground_y = self.calibration.tackle_bag_bottom
        return foot_x, ground_y
    
    def draw_grid(self, frame: np.ndarray, color: Tuple[int, int, int] = (0, 255, 255)) -> np.ndarray:
        """
        Draw the grid system on frame.
        
        Args:
            frame: Input frame
            color: Grid line color (BGR)
            
        Returns:
            Frame with grid overlay
        """
        if not self.is_calibrated:
            return frame
        
        ref_x, ref_y = self.calibration.reference_point
        pixel_spacing = self.calibration.pixel_spacing
        
        # Draw reference point
        cv2.circle(frame, (ref_x, ref_y), 5, color, -1)
        cv2.putText(frame, "REF", (ref_x + 10, ref_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw horizontal grid lines
        for i in range(-10, 11):
            y_pos = ref_y - i * pixel_spacing
            if 0 <= y_pos < frame.shape[0]:
                self._draw_dashed_line(frame, (0, y_pos), (frame.shape[1], y_pos), color, 1)
        
        # Draw vertical grid lines
        for i in range(-10, 11):
            x_pos = ref_x + i * pixel_spacing
            if 0 <= x_pos < frame.shape[1]:
                self._draw_dashed_line(frame, (x_pos, ref_y), (x_pos, 0), color, 1)
        
        # Draw tackle bag reference
        tb_x, tb_y = self.calibration.tackle_bag_center
        cv2.circle(frame, (tb_x, tb_y), 8, (0, 255, 0), 2)
        cv2.putText(frame, "TB", (tb_x + 10, tb_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Draw ground line
        ground_y = self.calibration.tackle_bag_bottom
        cv2.line(frame, (0, ground_y), (frame.shape[1], ground_y), (255, 0, 0), 2)
        cv2.putText(frame, "GROUND", (10, ground_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        return frame
    
    def _draw_dashed_line(self, frame: np.ndarray, start: Tuple[int, int], 
                         end: Tuple[int, int], color: Tuple[int, int, int], 
                         thickness: int = 1, dash_length: int = 10):
        """Draw a dashed line on frame."""
        x1, y1 = start
        x2, y2 = end
        line_length = int(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
        
        for i in range(0, line_length, 2 * dash_length):
            start_x = int(x1 + (x2 - x1) * i / line_length)
            start_y = int(y1 + (y2 - y1) * i / line_length)
            end_x = int(x1 + (x2 - x1) * (i + dash_length) / line_length)
            end_y = int(y1 + (y2 - y1) * (i + dash_length) / line_length)
            cv2.line(frame, (start_x, start_y), (end_x, end_y), color, thickness)
    
    def get_calibration_info(self) -> Dict:
        """
        Get calibration information.
        
        Returns:
            Dictionary with calibration details
        """
        if not self.is_calibrated:
            return {"calibrated": False}
        
        return {
            "calibrated": True,
            "reference_point": self.calibration.reference_point,
            "tackle_bag_height_cm": self.calibration.tackle_bag_height_cm,
            "pixel_size_cm": self.calibration.pixel_size_cm,
            "pixel_spacing": self.calibration.pixel_spacing,
            "grid_spacing_cm": self.calibration.grid_spacing_cm,
            "tackle_bag_center": self.calibration.tackle_bag_center,
            "tackle_bag_bottom": self.calibration.tackle_bag_bottom,
            "conversion_factor": f"1 pixel = {self.calibration.pixel_size_cm:.3f} cm"
        }
    
    def validate_calibration(self, expected_tackle_bag_height_cm: float = 135.0, 
                           tolerance_cm: float = 5.0) -> bool:
        """
        Validate calibration against expected tackle bag height.
        
        Args:
            expected_tackle_bag_height_cm: Expected tackle bag height
            tolerance_cm: Tolerance for validation
            
        Returns:
            True if calibration is valid
        """
        if not self.is_calibrated:
            return False
        
        # Calculate expected pixel height
        expected_pixel_height = expected_tackle_bag_height_cm / self.calibration.pixel_size_cm
        
        # Check if calibration is within tolerance
        # This would need actual tackle bag detection to validate
        return True  # Placeholder - would need actual validation logic

def create_standardized_grid_system(tackle_bag_detections: List[Tuple[int, int, int, int]], 
                                  reference_point: Tuple[int, int] = (2755, 1678)) -> StandardizedGridSystem:
    """
    Create and calibrate a standardized grid system.
    
    Args:
        tackle_bag_detections: List of tackle bag detections (x, y, w, h)
        reference_point: Grid reference point
        
    Returns:
        Calibrated StandardizedGridSystem
    """
    grid_system = StandardizedGridSystem(reference_point=reference_point)
    
    if grid_system.calibrate_from_tackle_bag(tackle_bag_detections):
        return grid_system
    else:
        raise ValueError("Failed to calibrate grid system from tackle bag detections")

# Example usage and testing
if __name__ == "__main__":
    # Example tackle bag detections (x, y, w, h)
    sample_detections = [
        (2500, 1000, 50, 150),  # Example detection
        (2500, 1000, 52, 148),  # Slightly different
        (2500, 1000, 48, 152),  # Another variation
    ]
    
    try:
        # Create calibrated grid system
        grid_system = create_standardized_grid_system(sample_detections)
        
        # Print calibration info
        print("Grid System Calibration:")
        for key, value in grid_system.get_calibration_info().items():
            print(f"  {key}: {value}")
        
        # Test coordinate conversion
        test_x, test_y = 3000, 1200
        grid_x, grid_y = grid_system.get_grid_coordinates(test_x, test_y)
        distance = grid_system.get_distance_from_reference(test_x, test_y)
        
        print(f"\nCoordinate Conversion Test:")
        print(f"  Pixel coordinates: ({test_x}, {test_y})")
        print(f"  Grid coordinates: ({grid_x:.2f}m, {grid_y:.2f}m)")
        print(f"  Distance from reference: {distance:.2f}m")
        
    except ValueError as e:
        print(f"Error: {e}")
