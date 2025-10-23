import cv2
import numpy as np
import os
import json
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enhanced_tackle_bag_detector import EnhancedTackleBagDetector

@dataclass
class TackleEvent:
    """Represents a single tackle event with timing and metadata."""
    start_frame: int
    end_frame: int
    impact_frame: int
    pre_tackle_frames: int
    post_tackle_frames: int
    confidence: float
    orientation_changes: List[str]
    detection_history: List[Dict]

class TackleSegmentationSystem:
    """
    System for detecting tackle events in long videos and segmenting them into individual clips.
    
    This system:
    1. Monitors tackle bag orientation changes (upright -> horizontal)
    2. Detects tackle events based on orientation transitions
    3. Segments video into individual tackle clips
    4. Saves clips with metadata
    """
    
    def __init__(self, 
                 pre_tackle_buffer: int = 90,  # 3 seconds at 30fps
                 post_tackle_buffer: int = 60,  # 2 seconds at 30fps
                 min_tackle_duration: int = 30,  # 1 second minimum
                 orientation_stability_frames: int = 5):
        """
        Initialize the tackle segmentation system.
        
        Args:
            pre_tackle_buffer: Frames to include before tackle impact
            post_tackle_buffer: Frames to include after tackle impact
            min_tackle_duration: Minimum duration for a valid tackle event
            orientation_stability_frames: Frames needed for stable orientation detection
        """
        self.detector = EnhancedTackleBagDetector()
        self.pre_tackle_buffer = pre_tackle_buffer
        self.post_tackle_buffer = post_tackle_buffer
        self.min_tackle_duration = min_tackle_duration
        self.orientation_stability_frames = orientation_stability_frames
        
        # State tracking
        self.current_orientation = None
        self.orientation_change_frames = []
        self.tackle_events = []
        self.frame_number = 0
        
        # Detection history for analysis
        self.detection_history = []
        
    def analyze_video(self, video_path: str, output_dir: str = "tackle_segments") -> List[TackleEvent]:
        """
        Analyze video to detect tackle events.
        
        Args:
            video_path: Path to input video
            output_dir: Directory to save tackle segments
            
        Returns:
            List of detected tackle events
        """
        print(f"🎬 Analyzing video: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps
        
        print(f"📊 Video info: {total_frames} frames, {fps:.1f} FPS, {duration:.1f}s duration")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Process video frame by frame
        self.tackle_events = []
        self.frame_number = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect tackle bag
            detection = self.detector.detect_with_tracking(frame, self.frame_number)
            
            # Process detection
            self._process_detection(detection)
            
            # Check for tackle events
            self._check_for_tackle_events()
            
            # Store detection history
            self.detection_history.append({
                'frame': self.frame_number,
                'detection': detection,
                'orientation': detection['orientation'] if detection else None
            })
            
            self.frame_number += 1
            
            # Progress update
            if self.frame_number % 1000 == 0:
                progress = (self.frame_number / total_frames) * 100
                print(f"📈 Progress: {progress:.1f}% ({self.frame_number}/{total_frames} frames)")
        
        cap.release()
        
        print(f"✅ Analysis complete! Found {len(self.tackle_events)} tackle events")
        
        # Save metadata
        self._save_metadata(output_dir, video_path, total_frames, fps)
        
        return self.tackle_events
    
    def _process_detection(self, detection: Optional[Dict]):
        """Process a single detection and update state."""
        if detection is None:
            return
        
        current_orientation = detection['orientation']
        
        # Check for orientation change
        if (self.current_orientation is not None and 
            current_orientation != self.current_orientation and
            current_orientation != 'unknown'):
            
            # Record orientation change
            self.orientation_change_frames.append({
                'frame': self.frame_number,
                'from': self.current_orientation,
                'to': current_orientation,
                'detection': detection
            })
            
            print(f"🔄 Orientation change at frame {self.frame_number}: {self.current_orientation} -> {current_orientation}")
        
        self.current_orientation = current_orientation
    
    def _check_for_tackle_events(self):
        """Check for potential tackle events based on orientation changes."""
        if len(self.orientation_change_frames) == 0:
            return
        
        # Look for upright -> horizontal transitions (tackle impact)
        for i, change in enumerate(self.orientation_change_frames):
            if (change['from'] == 'upright' and 
                change['to'] == 'horizontal' and
                not self._is_change_processed(change)):
                
                # Check if this is a valid tackle event
                tackle_event = self._validate_tackle_event(change)
                if tackle_event:
                    self.tackle_events.append(tackle_event)
                    print(f"💥 Tackle event detected at frame {change['frame']}")
    
    def _is_change_processed(self, change: Dict) -> bool:
        """Check if an orientation change has already been processed."""
        for event in self.tackle_events:
            if abs(event.impact_frame - change['frame']) < 30:  # Within 1 second
                return True
        return False
    
    def _validate_tackle_event(self, change: Dict) -> Optional[TackleEvent]:
        """Validate if an orientation change represents a real tackle event."""
        impact_frame = change['frame']
        
        # Check for stable upright orientation before impact
        pre_frames = self._get_orientation_frames(impact_frame - 60, impact_frame, 'upright')
        if len(pre_frames) < 10:  # Need at least 10 frames of upright
            return None
        
        # Check for stable horizontal orientation after impact
        post_frames = self._get_orientation_frames(impact_frame, impact_frame + 60, 'horizontal')
        if len(post_frames) < 10:  # Need at least 10 frames of horizontal
            return None
        
        # Calculate event boundaries
        start_frame = max(0, impact_frame - self.pre_tackle_buffer)
        end_frame = min(len(self.detection_history) - 1, impact_frame + self.post_tackle_buffer)
        
        # Ensure minimum duration
        if end_frame - start_frame < self.min_tackle_duration:
            return None
        
        # Calculate confidence based on detection quality
        confidence = self._calculate_event_confidence(impact_frame)
        
        # Get orientation changes in this event
        orientation_changes = self._get_event_orientation_changes(start_frame, end_frame)
        
        # Get detection history for this event
        detection_history = self.detection_history[start_frame:end_frame + 1]
        
        return TackleEvent(
            start_frame=start_frame,
            end_frame=end_frame,
            impact_frame=impact_frame,
            pre_tackle_frames=self.pre_tackle_buffer,
            post_tackle_frames=self.post_tackle_buffer,
            confidence=confidence,
            orientation_changes=orientation_changes,
            detection_history=detection_history
        )
    
    def _get_orientation_frames(self, start_frame: int, end_frame: int, target_orientation: str) -> List[int]:
        """Get frames with specific orientation in a range."""
        frames = []
        for i in range(max(0, start_frame), min(len(self.detection_history), end_frame)):
            if (self.detection_history[i]['detection'] and 
                self.detection_history[i]['detection']['orientation'] == target_orientation):
                frames.append(i)
        return frames
    
    def _calculate_event_confidence(self, impact_frame: int) -> float:
        """Calculate confidence score for a tackle event."""
        # Get detections around impact frame
        window_start = max(0, impact_frame - 30)
        window_end = min(len(self.detection_history), impact_frame + 30)
        
        detections = []
        for i in range(window_start, window_end):
            if self.detection_history[i]['detection']:
                detections.append(self.detection_history[i]['detection'])
        
        if not detections:
            return 0.0
        
        # Calculate average confidence
        avg_confidence = sum(det['confidence'] for det in detections) / len(detections)
        
        # Bonus for consistent detections
        consistency_bonus = min(1.0, len(detections) / 30)
        
        return min(1.0, avg_confidence + consistency_bonus * 0.2)
    
    def _get_event_orientation_changes(self, start_frame: int, end_frame: int) -> List[str]:
        """Get orientation changes within an event."""
        changes = []
        for change in self.orientation_change_frames:
            if start_frame <= change['frame'] <= end_frame:
                changes.append(f"{change['from']}->{change['to']}")
        return changes
    
    def _save_metadata(self, output_dir: str, video_path: str, total_frames: int, fps: float):
        """Save analysis metadata to JSON file."""
        metadata = {
            'video_path': video_path,
            'total_frames': total_frames,
            'fps': fps,
            'duration_seconds': total_frames / fps,
            'tackle_events_count': len(self.tackle_events),
            'tackle_events': [
                {
                    'start_frame': event.start_frame,
                    'end_frame': event.end_frame,
                    'impact_frame': event.impact_frame,
                    'confidence': event.confidence,
                    'duration_frames': event.end_frame - event.start_frame,
                    'duration_seconds': (event.end_frame - event.start_frame) / fps,
                    'orientation_changes': event.orientation_changes
                }
                for event in self.tackle_events
            ],
            'analysis_parameters': {
                'pre_tackle_buffer': self.pre_tackle_buffer,
                'post_tackle_buffer': self.post_tackle_buffer,
                'min_tackle_duration': self.min_tackle_duration,
                'orientation_stability_frames': self.orientation_stability_frames
            }
        }
        
        metadata_path = os.path.join(output_dir, 'tackle_analysis_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"💾 Metadata saved to: {metadata_path}")
    
    def create_tackle_clips(self, video_path: str, tackle_events: List[TackleEvent], 
                          output_dir: str = "tackle_segments") -> List[str]:
        """
        Create individual video clips for each tackle event.
        
        Args:
            video_path: Path to input video
            tackle_events: List of tackle events
            output_dir: Directory to save clips
            
        Returns:
            List of created clip file paths
        """
        print(f"✂️ Creating {len(tackle_events)} tackle clips...")
        
        # Open input video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        created_clips = []
        
        for i, event in enumerate(tackle_events):
            print(f"🎬 Creating clip {i+1}/{len(tackle_events)} (frames {event.start_frame}-{event.end_frame})")
            
            # Create output filename
            clip_filename = f"tackle_{i+1:03d}_frame_{event.start_frame}_{event.end_frame}.mp4"
            clip_path = os.path.join(output_dir, clip_filename)
            
            # Set up video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(clip_path, fourcc, fps, (width, height))
            
            # Seek to start frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, event.start_frame)
            
            # Write frames
            for frame_num in range(event.start_frame, event.end_frame + 1):
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Add frame number and tackle info overlay
                frame = self._add_clip_overlay(frame, frame_num, event, i + 1)
                
                out.write(frame)
            
            out.release()
            created_clips.append(clip_path)
            
            print(f"✅ Created: {clip_filename}")
        
        cap.release()
        print(f"🎉 Created {len(created_clips)} tackle clips in {output_dir}")
        
        return created_clips
    
    def _add_clip_overlay(self, frame: np.ndarray, frame_num: int, event: TackleEvent, clip_num: int) -> np.ndarray:
        """Add informational overlay to clip frames."""
        # Add clip number and frame info
        cv2.putText(frame, f"Tackle #{clip_num}", (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        cv2.putText(frame, f"Frame: {frame_num}", (50, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Highlight impact frame
        if frame_num == event.impact_frame:
            cv2.putText(frame, "IMPACT!", (50, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        
        # Add confidence score
        cv2.putText(frame, f"Confidence: {event.confidence:.2f}", (50, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        return frame

def main():
    """Example usage of the tackle segmentation system."""
    # Initialize system
    segmenter = TackleSegmentationSystem(
        pre_tackle_buffer=90,  # 3 seconds at 30fps
        post_tackle_buffer=60,  # 2 seconds at 30fps
        min_tackle_duration=30,  # 1 second minimum
        orientation_stability_frames=5
    )
    
    # Analyze video
    video_path = "/Users/rowanbrown/Documents/GitHub/TEST/pose-estimation-project/src/TEST 1.MOV"
    output_dir = "tackle_segments"
    
    try:
        # Detect tackle events
        tackle_events = segmenter.analyze_video(video_path, output_dir)
        
        if tackle_events:
            # Create individual clips
            clip_paths = segmenter.create_tackle_clips(video_path, tackle_events, output_dir)
            
            print(f"\n🎉 SUCCESS! Found {len(tackle_events)} tackle events")
            print(f"📁 Clips saved to: {output_dir}")
            print(f"📊 Metadata saved to: {output_dir}/tackle_analysis_metadata.json")
        else:
            print("❌ No tackle events detected. Try adjusting detection parameters.")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
