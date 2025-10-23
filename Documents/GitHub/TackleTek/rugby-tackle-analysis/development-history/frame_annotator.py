import cv2
import numpy as np

class FrameAnnotator:
    @staticmethod
    def draw_dashed_line(frame, start_point, end_point, color, thickness=1, dash_length=10):
        x1, y1 = start_point
        x2, y2 = end_point
        line_length = int(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
        for i in range(0, line_length, 2 * dash_length):
            start = (int(x1 + (x2 - x1) * i / line_length), int(y1 + (y2 - y1) * i / line_length))
            end = (int(x1 + (x2 - x1) * (i + dash_length) / line_length), int(y1 + (y2 - y1) * (i + dash_length) / line_length))
            cv2.line(frame, start, end, color, thickness)

    @staticmethod
    def annotate_frame_with_lines(frame, pixel_spacing):
        FrameAnnotator.draw_dashed_line(frame, (0, 1678), (3840, 1678), (0, 255, 255), 1)
        for i in range(-10, 11):
            x_pos = 2755 + i * pixel_spacing
            if 0 <= x_pos <= 3840:
                FrameAnnotator.draw_dashed_line(frame, (x_pos, 1678), (x_pos, 0), (0, 255, 255), 1)
        for i in range(1, 11):
            y_pos = 1678 - i * pixel_spacing
            if y_pos >= 0:
                FrameAnnotator.draw_dashed_line(frame, (0, y_pos), (3840, y_pos), (0, 255, 255), 1)
        return frame