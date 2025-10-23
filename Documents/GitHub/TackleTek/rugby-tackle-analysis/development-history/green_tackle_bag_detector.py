import cv2
import numpy as np
import pygame
import time

class TackleBagDetector:
    def __init__(self):
        # Green color range for tackle bag detection
        self.lower_green = np.array([5, 150, 140])
        self.upper_green = np.array([70, 255, 180])
        
        # Create different sized kernels for morphological operations
        # Adjusted kernel sizes for 1280x720 resolution
        self.kernel_small = np.ones((3, 3), np.uint8)  # Reduced from 5x5
        self.kernel_medium = np.ones((7, 7), np.uint8)  # Reduced from 10x10
        self.kernel_large = np.ones((10, 10), np.uint8)  # Reduced from 15x15
        
        # Store tackle bag dimensions
        self.TB_lhs = 0
        self.TB_rhs = 0
        self.TB_top = 0
        self.TB_bottom = 0
        self.TB_width = 0
        self.TB_height = 0
        
        # For dimension stabilization
        self.detection_history = []
        self.stable_detection = None
        self.frames_processed = 0
        self.stabilization_frames = 1  # Reduced to 1 frame for immediate detection
        
        # For color monitoring
        self.last_green_ratio = 0
        self.color_change_threshold = 0.2  # 20% change threshold
        
        # Expected tackle bag dimensions at 1280x720
        self.expected_width = 155  # Width in pixels at 1280x720
        self.expected_height = 54  # Height in pixels at 1280x720
        self.expected_ratio = 0.33  # Expected aspect ratio
        
    def check_color_change(self, frame, x, y, w, h):
        """Check if the color properties within the boundary have changed significantly"""
        # Extract the region of interest
        roi = frame[y:y+h, x:x+w]
        if roi.size == 0:
            return True
            
        # Convert to HSV
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Create mask for green color
        mask = cv2.inRange(hsv_roi, self.lower_green, self.upper_green)
        
        # Calculate green ratio
        green_ratio = np.sum(mask > 0) / mask.size
        
        # Check for significant change
        if self.last_green_ratio > 0:
            change = abs(green_ratio - self.last_green_ratio)
            if change > self.color_change_threshold:
                return True
                
        self.last_green_ratio = green_ratio
        return False
        
    def stabilize_dimensions(self, detection):
        """Stabilize dimensions after collecting enough frames"""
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
        
    def detect_tackle_bag(self, frame):
        """Detect tackle bag in the frame"""
        # If we have a stable detection, check for color changes
        if self.stable_detection:
            x, y, w, h = self.stable_detection
            if self.check_color_change(frame, x, y, w, h):
                # Reset detection if color has changed significantly
                self.detection_history = []
                self.frames_processed = 0
                self.stable_detection = None
                self.last_green_ratio = 0
                print("Color change detected - resetting detection")
        
        # Convert to HSV and create mask
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        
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
            
            # Adjust aspect ratio if needed
            aspect_ratio = h / w
            if aspect_ratio < self.expected_ratio:
                new_h = int(w * self.expected_ratio)
                y = max(0, y - (new_h - h) // 2)
                h = new_h
            elif aspect_ratio > self.expected_ratio:
                new_w = int(h / self.expected_ratio)
                x = max(0, x - (new_w - w) // 2)
                w = new_w
            
            # Stabilize dimensions
            return self.stabilize_dimensions((x, y, w, h))
        
        # If no detection, clear history and return None
        self.detection_history = []
        self.frames_processed = 0
        self.stable_detection = None
        self.last_green_ratio = 0
        return None

def cv2_to_pygame(cv2_image):
    """Convert OpenCV image to Pygame surface"""
    # Convert from BGR to RGB
    rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    # Convert to Pygame surface
    return pygame.surfarray.make_surface(rgb_image.swapaxes(0,1))

def main():
    # Initialize Pygame
    pygame.init()
    
    # Initialize detector
    detector = TackleBagDetector()
    
    # Open video file
    video_path = '/Users/rowanbrown/Library/Mobile Documents/com~apple~CloudDocs/Documents/GitHub/TackleTekAI/videos/prototype 4/video cut 2.mp4'
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Error: Could not open video file")
        return
        
    # Set resolution to match main.py
    frame_width = 1280
    frame_height = 720
    
    # Create Pygame window
    screen = pygame.display.set_mode((frame_width, frame_height))
    pygame.display.set_caption('Tackle Bag Detection')
    
    # Initialize clock for FPS control
    clock = pygame.time.Clock()
    
    running = True
    last_frame_count = 0
    while running:
        # Handle Pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
        
        # Read frame from video
        ret, frame = cap.read()
        if not ret:
            # Reset video to beginning when we reach the end
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            # Reset detection when video loops
            detector.detection_history = []
            detector.frames_processed = 0
            detector.stable_detection = None
            detector.last_green_ratio = 0
            print("Video looped - resetting detection")
            continue
            
        # Resize frame to match main.py resolution
        frame = cv2.resize(frame, (frame_width, frame_height))
            
        # Detect tackle bag
        tackle_bag = detector.detect_tackle_bag(frame)
        
        # Convert frame to Pygame surface
        surface = cv2_to_pygame(frame)
        
        # Draw detection
        if tackle_bag:
            x, y, w, h = tackle_bag
            pygame.draw.rect(surface, (0, 255, 0), (x, y, w, h), 2)  # Green rectangle
            font = pygame.font.Font(None, 36)
            text = font.render('Tackle Bag', True, (0, 255, 0))
            surface.blit(text, (x, y-30))
            
            # Draw dimensions
            dim_text = f"W: {w}, H: {h}, Ratio: {h/w:.2f}"
            dim_surface = font.render(dim_text, True, (255, 255, 255))
            surface.blit(dim_surface, (x, y+h+10))
            
            # Draw stabilization status
            if detector.frames_processed < detector.stabilization_frames:
                status_text = f"Stabilizing: {detector.frames_processed}/{detector.stabilization_frames}"
            else:
                status_text = "Stable"
            status_surface = font.render(status_text, True, (255, 255, 255))
            surface.blit(status_surface, (10, 10))
            
            # Draw color monitoring status
            if detector.last_green_ratio > 0:
                color_text = f"Green ratio: {detector.last_green_ratio:.2f}"
                color_surface = font.render(color_text, True, (255, 255, 255))
                surface.blit(color_surface, (10, 50))
        
        # Display frame
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        
        # Control FPS
        clock.tick(30)  # Set to 30 FPS to match main.py
            
    # Clean up
    cap.release()
    pygame.quit()

if __name__ == "__main__":
    main() 