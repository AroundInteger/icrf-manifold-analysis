def start_camera():
    import cv2
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Could not open video device")
    return cap

def capture_frame(camera):
    ret, frame = camera.read()
    if not ret:
        raise Exception("Could not read frame from camera")
    return frame

def release_camera(camera):
    camera.release()
    cv2.destroyAllWindows()