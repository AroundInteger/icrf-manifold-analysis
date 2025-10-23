import cv2
import numpy as np

class BlueRectangleDetector:
    def __init__(self):
        self.lower_blue = np.array([100, 50, 100])
        self.upper_blue = np.array([140, 220, 220])
        self.kernel = np.ones((10, 10), np.uint8)

    def detect(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_blue, self.upper_blue)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            aspect_ratio = h / w
            self.TB_lhs = x
            self.TB_rhs = x + w
            self.TB_top = y
            self.TB_bottom = y + h
            self.TB_width = w
            self.TB_height = h

            if aspect_ratio < 3:
                new_h = int(w * 3)
                y = max(0, y - (new_h - h) // 2)
                h = new_h
            elif aspect_ratio > 3:
                new_w = int(h / 3)
                x = max(0, x - (new_w - w) // 2)
                w = new_w
            return (x, y, w, h)
        return None