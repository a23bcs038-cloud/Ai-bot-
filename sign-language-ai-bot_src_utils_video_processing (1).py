import cv2
import numpy as np

class VideoProcessor:
    def __init__(self):
        self.capture = None

    def start_capture(self):
        """Start video capture from webcam"""
        self.capture = cv2.VideoCapture(0)
        if not self.capture.isOpened():
            raise Exception("Could not open video capture")

    def get_frame(self):
        """Get a frame from the video capture"""
        if self.capture is None:
            return None
        
        ret, frame = self.capture.read()
        if ret:
            # Convert frame to RGB for display in Kivy
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame
        return None

    def stop_capture(self):
        """Stop and release video capture"""
        if self.capture is not None:
            self.capture.release()
            self.capture = None
